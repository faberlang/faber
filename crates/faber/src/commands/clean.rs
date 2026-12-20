//! Operator cache cleanup for `faber clean --ir-cache`.
//!
//! Cleans the package-local v1 IR and emitted-output cache store (`target/faber/ir/v1`,
//! including its `outputs/` subtree) via [`radix::program::ir_cache::clean_store_with_hook`] so
//! active `ReaderPin` leases and unreadable pins are inspected and honored under `commit.lock`.
//!
//! Safety invariants:
//! - Strictly scoped to `<package_root>/target/faber/ir/v1`.
//! - Authored sources and unrelated `target/` files are never inspected or modified.
//! - Symlinked container directories abort with [`MaintenanceError::UnsafePath`].
//! - Symlinked files are never followed and never unlinked.
//! - `commit.lock` is never unlinked.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use radix::program::ir_cache::{
    BLOB_EXTENSION, BLOBS_DIR_NAME, CleanHookReport, CleanReport, GenerationStore,
    MaintenanceError, STORE_RELATIVE_ROOT, StorageBudget, clean_store_with_hook,
};

/// Subdirectory under `target/faber/ir/v1` owning emitted artifact blobs, index entries, and staging.
pub(super) const OUTPUTS_DIR_NAME: &str = "outputs";

/// Subdirectory under `outputs/` holding atomic key-to-record-blob index pointers.
pub(super) const OUTPUT_INDEX_DIR_NAME: &str = "index";

/// Subdirectory under `outputs/` holding same-filesystem temporary files for index/blob swaps.
pub(super) const OUTPUT_TMP_DIR_NAME: &str = "tmp";

const OUTPUT_INDEX_EXTENSION: &str = "json";
const SHARD_PREFIX_LEN: usize = 2;

/// Execute `faber clean --ir-cache [PATH]`.
pub(super) fn cmd_clean(args: &crate::cli::CleanArgs) {
    let input_path = faber_cli::package::absolutize_path(&args.path);
    let spec = match faber_cli::package::discover_package(&input_path) {
        Ok(spec) => spec,
        Err(diag) => faber_cli::package::fail_with_diagnostic(&diag),
    };
    let store_root = spec.package_root.join(STORE_RELATIVE_ROOT);
    let stale_tmp_age = StorageBudget::default().stale_tmp_age;

    match clean_ir_cache(&store_root, stale_tmp_age) {
        Ok(report) => {
            let removed = report.bytes_before.saturating_sub(report.bytes_after);
            if report.bytes_before == 0
                && report.pinned_generations_preserved == 0
                && report.unreadable_pins == 0
            {
                println!("IR cache already clean: {}", store_root.display());
            } else if report.pinned_generations_preserved > 0 || report.unreadable_pins > 0 {
                println!(
                    "cleaned IR cache: {removed} bytes removed ({} bytes remaining; {} pinned generation(s) preserved, {} unreadable pin(s) retained)",
                    report.bytes_after, report.pinned_generations_preserved, report.unreadable_pins
                );
            } else {
                println!("cleaned IR cache: {removed} bytes removed");
            }
        }
        Err(err @ MaintenanceError::UnsafePath { .. }) => {
            eprintln!("error: {err}");
            faber_cli::exit_status::exit_data_error();
        }
        Err(err) => {
            eprintln!("error: {err}");
            faber_cli::exit_status::exit_cant_create();
        }
    }
}

/// Clean `<store_root>` (including `outputs/`) while holding `commit.lock` and honoring pins.
pub(super) fn clean_ir_cache(
    store_root: &Path,
    stale_tmp_age: Duration,
) -> Result<CleanReport, MaintenanceError> {
    clean_ir_cache_at(store_root, stale_tmp_age, SystemTime::now())
}

/// Variant of [`clean_ir_cache`] accepting an explicit reference timestamp for deterministic
/// staleness checks.
pub(super) fn clean_ir_cache_at(
    store_root: &Path,
    stale_tmp_age: Duration,
    now: SystemTime,
) -> Result<CleanReport, MaintenanceError> {
    let store = GenerationStore::new(store_root);
    let report = clean_store_with_hook(&store, stale_tmp_age, |canonical_root, all_unpinned| {
        let hook_report = clean_outputs_locked(canonical_root, all_unpinned, stale_tmp_age, now)?;
        if all_unpinned {
            prune_empty_blobs_shards(canonical_root);
        }
        Ok(hook_report)
    })?;
    Ok(report)
}

/// Measure total bytes in `<cache_root>/outputs` (`index/`, `blobs/`, and `tmp/`) without
/// creating directories or following symlinks.
pub(super) fn measure_outputs_bytes_if_exists(cache_root: &Path) -> Result<u64, MaintenanceError> {
    let meta = match fs::symlink_metadata(cache_root) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(0),
        Err(err) => return Err(io_error(cache_root, "lstat cache root", &err)),
    };
    if !meta.file_type().is_dir() && !meta.file_type().is_symlink() {
        return Err(MaintenanceError::UnsafePath {
            path: cache_root.to_path_buf(),
            detail: "IR cache root is not a directory".to_owned(),
        });
    }
    let canonical_root = match fs::canonicalize(cache_root) {
        Ok(path) => path,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(0),
        Err(err) => return Err(io_error(cache_root, "canonicalize cache root", &err)),
    };
    let hook = clean_outputs_locked(
        &canonical_root,
        false,
        Duration::MAX,
        SystemTime::UNIX_EPOCH,
    )?;
    Ok(hook.bytes_remaining)
}

fn clean_outputs_locked(
    canonical_store_root: &Path,
    all_unpinned: bool,
    stale_tmp_age: Duration,
    now: SystemTime,
) -> Result<CleanHookReport, MaintenanceError> {
    let outputs_dir = canonical_store_root.join(OUTPUTS_DIR_NAME);
    if !check_contained_dir(&outputs_dir, canonical_store_root, &outputs_dir)? {
        return Ok(CleanHookReport::default());
    }

    let mut bytes_removed = 0u64;
    let mut bytes_remaining = 0u64;

    let (index_rem, index_left, index_dir) = process_flat_dir(
        &outputs_dir,
        canonical_store_root,
        OUTPUT_INDEX_DIR_NAME,
        Some(OUTPUT_INDEX_EXTENSION),
        all_unpinned,
        None,
    )?;
    bytes_removed = bytes_removed.saturating_add(index_rem);
    bytes_remaining = bytes_remaining.saturating_add(index_left);

    let (blob_rem, blob_left, blobs_dir, shard_dirs) =
        process_output_blobs(&outputs_dir, canonical_store_root, all_unpinned)?;
    bytes_removed = bytes_removed.saturating_add(blob_rem);
    bytes_remaining = bytes_remaining.saturating_add(blob_left);

    let age_filter = if all_unpinned {
        Some((now, stale_tmp_age))
    } else {
        None
    };
    let (tmp_rem, tmp_left, tmp_dir) = process_flat_dir(
        &outputs_dir,
        canonical_store_root,
        OUTPUT_TMP_DIR_NAME,
        None,
        all_unpinned,
        age_filter,
    )?;
    bytes_removed = bytes_removed.saturating_add(tmp_rem);
    bytes_remaining = bytes_remaining.saturating_add(tmp_left);

    if all_unpinned {
        for shard in shard_dirs {
            remove_dir_if_empty(&shard);
        }
        if let Some(dir) = blobs_dir {
            remove_dir_if_empty(&dir);
        }
        if let Some(dir) = index_dir {
            remove_dir_if_empty(&dir);
        }
        if let Some(dir) = tmp_dir {
            remove_dir_if_empty(&dir);
        }
        remove_dir_if_empty(&outputs_dir);
    }

    Ok(CleanHookReport {
        bytes_removed,
        bytes_remaining,
    })
}

fn process_flat_dir(
    outputs_dir: &Path,
    canonical_store_root: &Path,
    child_name: &str,
    required_ext: Option<&str>,
    remove_files: bool,
    age_filter: Option<(SystemTime, Duration)>,
) -> Result<(u64, u64, Option<PathBuf>), MaintenanceError> {
    let dir = outputs_dir.join(child_name);
    if !check_contained_dir(&dir, canonical_store_root, &dir)? {
        return Ok((0, 0, None));
    }
    let mut removed = 0u64;
    let mut remaining = 0u64;
    let entries = fs::read_dir(&dir).map_err(|err| io_error(&dir, "read outputs subdir", &err))?;
    for entry_res in entries {
        let entry = match entry_res {
            Ok(entry) => entry,
            Err(err) if err.kind() == ErrorKind::NotFound => continue,
            Err(err) => return Err(io_error(&dir, "iterate outputs subdir", &err)),
        };
        let file_name = entry.file_name();
        if let Some(ext) = required_ext {
            let Some(name_str) = file_name.to_str() else {
                continue;
            };
            if !has_extension(name_str, ext) {
                continue;
            }
        }
        let path = dir.join(&file_name);
        let Some(meta) = inspect_contained_regular_file(&path, canonical_store_root, &path)? else {
            continue;
        };
        let len = meta.len();
        let eligible_to_remove = remove_files
            && match age_filter {
                Some((now, min_age)) => {
                    let modified = meta.modified().unwrap_or(UNIX_EPOCH);
                    now.duration_since(modified).is_ok_and(|age| age >= min_age)
                }
                None => true,
            };
        if eligible_to_remove && remove_regular_file_if_present(&path)? {
            removed = removed.saturating_add(len);
        } else {
            remaining = remaining.saturating_add(len);
        }
    }
    Ok((removed, remaining, Some(dir)))
}

fn process_output_blobs(
    outputs_dir: &Path,
    canonical_store_root: &Path,
    remove_files: bool,
) -> Result<(u64, u64, Option<PathBuf>, Vec<PathBuf>), MaintenanceError> {
    let blobs_dir = outputs_dir.join(BLOBS_DIR_NAME);
    if !check_contained_dir(&blobs_dir, canonical_store_root, &blobs_dir)? {
        return Ok((0, 0, None, Vec::new()));
    }
    let mut removed = 0u64;
    let mut remaining = 0u64;
    let mut shard_dirs = Vec::new();
    let shards =
        fs::read_dir(&blobs_dir).map_err(|err| io_error(&blobs_dir, "read outputs blobs", &err))?;
    for shard_res in shards {
        let shard_entry = match shard_res {
            Ok(entry) => entry,
            Err(err) if err.kind() == ErrorKind::NotFound => continue,
            Err(err) => return Err(io_error(&blobs_dir, "iterate outputs blobs", &err)),
        };
        let shard_name = shard_entry.file_name();
        let Some(shard_str) = shard_name.to_str() else {
            continue;
        };
        if !is_valid_shard_name(shard_str) {
            continue;
        }
        let shard_dir = blobs_dir.join(&shard_name);
        if !check_contained_dir(&shard_dir, canonical_store_root, &shard_dir)? {
            continue;
        }
        shard_dirs.push(shard_dir.clone());
        let files = fs::read_dir(&shard_dir)
            .map_err(|err| io_error(&shard_dir, "read outputs blob shard", &err))?;
        for file_res in files {
            let file_entry = match file_res {
                Ok(entry) => entry,
                Err(err) if err.kind() == ErrorKind::NotFound => continue,
                Err(err) => return Err(io_error(&shard_dir, "iterate outputs blob shard", &err)),
            };
            let file_name = file_entry.file_name();
            let Some(name_str) = file_name.to_str() else {
                continue;
            };
            if !has_extension(name_str, BLOB_EXTENSION) {
                continue;
            }
            let path = shard_dir.join(&file_name);
            let Some(meta) = inspect_contained_regular_file(&path, canonical_store_root, &path)?
            else {
                continue;
            };
            let len = meta.len();
            if remove_files && remove_regular_file_if_present(&path)? {
                removed = removed.saturating_add(len);
            } else {
                remaining = remaining.saturating_add(len);
            }
        }
    }
    Ok((removed, remaining, Some(blobs_dir), shard_dirs))
}

fn prune_empty_blobs_shards(canonical_store_root: &Path) {
    let blobs_dir = canonical_store_root.join(BLOBS_DIR_NAME);
    if !matches!(
        check_contained_dir(&blobs_dir, canonical_store_root, &blobs_dir),
        Ok(true)
    ) {
        return;
    }
    let Ok(shards) = fs::read_dir(&blobs_dir) else {
        return;
    };
    for shard_entry in shards.flatten() {
        let shard_name = shard_entry.file_name();
        let Some(shard_str) = shard_name.to_str() else {
            continue;
        };
        if !is_valid_shard_name(shard_str) {
            continue;
        }
        let shard_dir = blobs_dir.join(&shard_name);
        if matches!(
            check_contained_dir(&shard_dir, canonical_store_root, &shard_dir),
            Ok(true)
        ) {
            remove_dir_if_empty(&shard_dir);
        }
    }
}

fn check_contained_dir(
    path: &Path,
    canonical_root: &Path,
    expected_canonical: &Path,
) -> Result<bool, MaintenanceError> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(false),
        Err(err) => return Err(io_error(path, "lstat cache directory", &err)),
    };
    if meta.file_type().is_symlink() {
        return Err(MaintenanceError::UnsafePath {
            path: path.to_path_buf(),
            detail: "refusing symlink directory inside IR cache store".to_owned(),
        });
    }
    if !meta.file_type().is_dir() {
        return Err(MaintenanceError::UnsafePath {
            path: path.to_path_buf(),
            detail: "expected directory inside IR cache store".to_owned(),
        });
    }
    let canonical = match fs::canonicalize(path) {
        Ok(path) => path,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(false),
        Err(err) => return Err(io_error(path, "canonicalize cache directory", &err)),
    };
    if !canonical.starts_with(canonical_root) || canonical != expected_canonical {
        return Err(MaintenanceError::UnsafePath {
            path: path.to_path_buf(),
            detail: "cache directory escapes canonical store root".to_owned(),
        });
    }
    Ok(true)
}

fn inspect_contained_regular_file(
    path: &Path,
    canonical_root: &Path,
    expected_canonical: &Path,
) -> Result<Option<fs::Metadata>, MaintenanceError> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(io_error(path, "lstat cache file", &err)),
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Ok(None);
    }
    let canonical = match fs::canonicalize(path) {
        Ok(path) => path,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(io_error(path, "canonicalize cache file", &err)),
    };
    if !canonical.starts_with(canonical_root) || canonical != expected_canonical {
        return Ok(None);
    }
    Ok(Some(meta))
}

fn remove_regular_file_if_present(path: &Path) -> Result<bool, MaintenanceError> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(false),
        Err(err) => return Err(io_error(path, "lstat cache file", &err)),
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Ok(false);
    }
    match fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(false),
        Err(err) => Err(io_error(path, "remove cache file", &err)),
    }
}

fn remove_dir_if_empty(dir: &Path) {
    let Ok(meta) = fs::symlink_metadata(dir) else {
        return;
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
        return;
    }
    drop(fs::remove_dir(dir));
}

fn is_valid_shard_name(name: &str) -> bool {
    name.len() == SHARD_PREFIX_LEN
        && name
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn has_extension(name: &str, ext: &str) -> bool {
    name.strip_suffix(ext)
        .is_some_and(|stem| stem.ends_with('.'))
}

fn io_error(path: &Path, operation: &'static str, err: &std::io::Error) -> MaintenanceError {
    MaintenanceError::Io {
        path: path.to_path_buf(),
        operation,
        detail: err.to_string(),
    }
}
