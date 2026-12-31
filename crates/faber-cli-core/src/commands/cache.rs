//! Operator IR cache management for `faber cache <status|clean|gc|doctor>`.
//!
//! Manages the checkout-local v2 IR and emitted-output cache store (`target/faber/ir/v2`) and
//! cleans legacy v1 stores (`target/faber/ir/v1`) while honoring each version's concurrency
//! contract:
//! - `status`: pure read-only breakdown of bytes vs. built-in [`StorageBudget::default`] and
//!   lock contention probe (never creates directories or fabricates active reader counts).
//! - `clean`: sweeps all disposable entries under `target/faber/ir/v2` (including fresh `tmp/`,
//!   orphaned staging directories, and unexpected regular files) while preserving live
//!   `lifetime.lock`/`commit.lock` and never following or unlinking symlinks, and cleans legacy
//!   `target/faber/ir/v1` under v1's `commit.lock` and `pins/*.json`. Reports busy with nonzero
//!   exit status on contention rather than masquerading as already clean.
//! - `gc`: runs bounded garbage collection immediately on `target/faber/ir/v2`.
//! - `doctor`: read-only integrity audit of heads, manifests, blob envelopes/SHA-256 digests,
//!   output indexes, `.fwlf` fragment checksums, staging leftovers, permissions, and symlinks.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use radix::program::ir_cache::{
    BLOB_EXTENSION, BLOBS_DIR_NAME, CleanHookReport, CleanReport, GenerationStore,
    MaintenanceError, STORE_RELATIVE_ROOT, STORE_V2_RELATIVE_ROOT, StorageBudget, V2CleanOutcome,
    V2GcOutcome, V2LockContentionStatus, V2Store, V2StoreError, V2StoreStatus,
    clean_store_at_with_hook, clean_store_with_hook, inspect_legacy_v1_store,
};
use serde::Serialize;

use super::cache_doctor;

/// Subdirectory under cache root owning emitted artifact blobs, index entries, and staging.
pub(super) const OUTPUTS_DIR_NAME: &str = "outputs";

/// Subdirectory under `outputs/` holding atomic key-to-record-blob index pointers.
pub(super) const OUTPUT_INDEX_DIR_NAME: &str = "index";

/// Subdirectory under `outputs/` holding same-filesystem temporary files for index/blob swaps.
pub(super) const OUTPUT_TMP_DIR_NAME: &str = "tmp";

/// Subdirectory under cache root owning L3 emitter-scoped Wasm module fragments.
pub(super) const WASM_FRAGMENTS_DIR_NAME: &str = "wasm-fragments";

/// Subdirectory under legacy v1 cache root isolating the `faber check` generation store.
pub(super) const CHECK_DIR_NAME: &str = "check";

/// Subdirectory under legacy v1 cache root isolating the `faber test` generation store.
pub(super) const TEST_DIR_NAME: &str = "test";

const OUTPUT_INDEX_EXTENSION: &str = "json";
const WASM_FRAGMENT_EXTENSION: &str = "fwlf";
const WASM_FRAGMENT_TMP_MARKER: &str = ".fwlf.tmp-";
const SHA256_HEX_LEN: usize = 64;
const SHARD_PREFIX_LEN: usize = 2;
const CACHE_JSON_SCHEMA_VERSION: u32 = 1;

/// Command-line arguments for `faber cache`.
#[derive(clap::Args, Debug, Clone)]
pub struct CacheArgs {
    #[command(subcommand)]
    pub command: CacheCommand,
}

/// Subcommands under `faber cache`.
#[derive(clap::Subcommand, Debug, Clone)]
pub enum CacheCommand {
    /// Report IR cache store location, size breakdown, built-in budget, and lock contention
    Status {
        /// Emit machine-readable JSON output
        #[arg(long)]
        json: bool,
        /// Package path or file inside a package (default: current directory).
        #[arg(default_value = ".", value_name = "PATH")]
        path: PathBuf,
    },
    /// Sweep all disposable v2 IR cache contents and clean legacy v1 respecting locks/pins
    Clean {
        /// Emit machine-readable JSON output
        #[arg(long)]
        json: bool,
        /// Package path or file inside a package (default: current directory).
        #[arg(default_value = ".", value_name = "PATH")]
        path: PathBuf,
    },
    /// Run bounded garbage collection immediately on the v2 IR cache store
    Gc {
        /// Emit machine-readable JSON output
        #[arg(long)]
        json: bool,
        /// Package path or file inside a package (default: current directory).
        #[arg(default_value = ".", value_name = "PATH")]
        path: PathBuf,
    },
    /// Run a read-only integrity, permission, and symlink safety audit on the IR cache
    Doctor {
        /// Emit machine-readable JSON output
        #[arg(long)]
        json: bool,
        /// Package path or file inside a package (default: current directory).
        #[arg(default_value = ".", value_name = "PATH")]
        path: PathBuf,
    },
}

/// Execute `faber cache <subcommand>`.
pub(super) fn cmd_cache(args: &CacheArgs) {
    match &args.command {
        CacheCommand::Status { json, path } => cmd_status(path, *json),
        CacheCommand::Clean { json, path } => cmd_clean(path, *json),
        CacheCommand::Gc { json, path } => cmd_gc(path, *json),
        CacheCommand::Doctor { json, path } => cmd_doctor(path, *json),
    }
}

fn discover_package_root(path: &Path) -> PathBuf {
    let input_path = faber_cli::package::absolutize_path(path);
    match faber_cli::package::discover_package(&input_path) {
        Ok(spec) => spec.package_root,
        Err(diag) => faber_cli::package::fail_with_diagnostic(&diag),
    }
}

fn exit_for_v2_error(err: &V2StoreError) -> ! {
    eprintln!("error: {err}");
    match err {
        V2StoreError::UnsafePath { .. } => faber_cli::exit_status::exit_data_error(),
        _ => faber_cli::exit_status::exit_cant_create(),
    }
}

fn exit_for_maintenance_error(err: &MaintenanceError) -> ! {
    eprintln!("error: {err}");
    match err {
        MaintenanceError::UnsafePath { .. } => faber_cli::exit_status::exit_data_error(),
        _ => faber_cli::exit_status::exit_cant_create(),
    }
}

#[derive(Serialize)]
struct LockStatusJson {
    lifetime: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    lifetime_detail: Option<String>,
    commit: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    commit_detail: Option<String>,
}

#[derive(Serialize)]
struct LegacyV1Json {
    path: String,
    exists: bool,
    bytes: u64,
}

#[derive(Serialize)]
struct CacheStatusJson {
    schema_version: u32,
    store: String,
    exists: bool,
    total_bytes: u64,
    budget_max_bytes: u64,
    heads_bytes: u64,
    heads_count: usize,
    heads: Vec<String>,
    generations_bytes: u64,
    generations_count: usize,
    blobs_bytes: u64,
    blobs_count: usize,
    outputs_bytes: u64,
    outputs_index_count: usize,
    outputs_blob_count: usize,
    outputs_tmp_count: usize,
    wasm_fragments_bytes: u64,
    wasm_fragments_count: usize,
    llvm_fragments_bytes: u64,
    llvm_fragments_count: usize,
    llvm_thinlto_cache_bytes: u64,
    llvm_thinlto_cache_count: usize,
    tmp_bytes: u64,
    tmp_files_count: usize,
    stage_dirs_count: usize,
    budget_state_bytes: u64,
    lock_files_bytes: u64,
    other_bytes: u64,
    other_entries_count: usize,
    locks: LockStatusJson,
    legacy_v1: LegacyV1Json,
}

pub(super) fn lock_status_label(status: &V2LockContentionStatus) -> (&'static str, Option<String>) {
    match status {
        V2LockContentionStatus::Missing => ("missing", None),
        V2LockContentionStatus::Available => ("available", None),
        V2LockContentionStatus::Contended => ("contended", None),
        V2LockContentionStatus::Unavailable { detail } => ("unavailable", Some(detail.clone())),
        V2LockContentionStatus::Unsafe { path, detail } => {
            ("unsafe", Some(format!("{}: {detail}", path.display())))
        }
    }
}

fn cmd_status(path: &Path, json: bool) {
    let package_root = discover_package_root(path);
    let v2_root = package_root.join(STORE_V2_RELATIVE_ROOT);
    let v2_store = V2Store::new(&v2_root);
    let status = match v2_store.status() {
        Ok(status) => status,
        Err(err) => exit_for_v2_error(&err),
    };
    let legacy = match inspect_legacy_v1_store(&package_root) {
        Ok(legacy) => legacy,
        Err(err) => exit_for_maintenance_error(&err),
    };
    let budget_max_bytes = StorageBudget::default().max_bytes;

    if json {
        let (lifetime, lifetime_detail) = lock_status_label(&status.locks.lifetime);
        let (commit, commit_detail) = lock_status_label(&status.locks.commit);
        let payload = CacheStatusJson {
            schema_version: CACHE_JSON_SCHEMA_VERSION,
            store: status.root.display().to_string(),
            exists: status.exists,
            total_bytes: status.total_bytes,
            budget_max_bytes,
            heads_bytes: status.heads_bytes,
            heads_count: status.heads_count,
            heads: status.heads.into_iter().map(|r| r.to_string()).collect(),
            generations_bytes: status.generations_bytes,
            generations_count: status.generations_count,
            blobs_bytes: status.blobs_bytes,
            blobs_count: status.blobs_count,
            outputs_bytes: status.outputs_bytes,
            outputs_index_count: status.outputs_index_count,
            outputs_blob_count: status.outputs_blob_count,
            outputs_tmp_count: status.outputs_tmp_count,
            wasm_fragments_bytes: status.wasm_fragments_bytes,
            wasm_fragments_count: status.wasm_fragments_count,
            llvm_fragments_bytes: status.llvm_fragments_bytes,
            llvm_fragments_count: status.llvm_fragments_count,
            llvm_thinlto_cache_bytes: status.llvm_thinlto_cache_bytes,
            llvm_thinlto_cache_count: status.llvm_thinlto_cache_count,
            tmp_bytes: status.tmp_bytes,
            tmp_files_count: status.tmp_files_count,
            stage_dirs_count: status.stage_dirs_count,
            budget_state_bytes: status.budget_state_bytes,
            lock_files_bytes: status.lock_files_bytes,
            other_bytes: status.other_bytes,
            other_entries_count: status.other_entries_count,
            locks: LockStatusJson {
                lifetime,
                lifetime_detail,
                commit,
                commit_detail,
            },
            legacy_v1: LegacyV1Json {
                path: legacy.path.display().to_string(),
                exists: legacy.exists,
                bytes: legacy.bytes,
            },
        };
        print_json(&payload);
        return;
    }

    print_status_text(&status, budget_max_bytes, &legacy);
}

fn print_status_text(
    status: &V2StoreStatus,
    budget_max_bytes: u64,
    legacy: &radix::program::ir_cache::LegacyV1Inspection,
) {
    println!("store: {}", status.root.display());
    println!(
        "state: {}",
        if status.exists { "present" } else { "absent" }
    );
    println!(
        "total: {} bytes / {} bytes budget",
        status.total_bytes, budget_max_bytes
    );
    if status.exists {
        let head_list = if status.heads.is_empty() {
            "none".to_owned()
        } else {
            status
                .heads
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        };
        println!(
            "  heads: {} bytes ({} head(s): {head_list})",
            status.heads_bytes, status.heads_count
        );
        println!(
            "  generations: {} bytes ({} manifest(s))",
            status.generations_bytes, status.generations_count
        );
        println!(
            "  blobs: {} bytes ({} blob(s))",
            status.blobs_bytes, status.blobs_count
        );
        println!(
            "  outputs: {} bytes ({} index, {} blob(s), {} tmp)",
            status.outputs_bytes,
            status.outputs_index_count,
            status.outputs_blob_count,
            status.outputs_tmp_count
        );
        println!(
            "  wasm-fragments: {} bytes ({} file(s))",
            status.wasm_fragments_bytes, status.wasm_fragments_count
        );
        println!(
            "  llvm-fragments: {} bytes ({} file(s))",
            status.llvm_fragments_bytes, status.llvm_fragments_count
        );
        if status.llvm_thinlto_cache_bytes > 0 || status.llvm_thinlto_cache_count > 0 {
            println!(
                "  llvm-thinlto-cache: {} bytes ({} file(s))",
                status.llvm_thinlto_cache_bytes, status.llvm_thinlto_cache_count
            );
        }
        println!(
            "  tmp: {} bytes ({} file(s), {} stage dir(s))",
            status.tmp_bytes, status.tmp_files_count, status.stage_dirs_count
        );
        println!("  budget-state: {} bytes", status.budget_state_bytes);
        println!("  locks-files: {} bytes", status.lock_files_bytes);
        if status.other_bytes > 0 || status.other_entries_count > 0 {
            println!(
                "  other: {} bytes ({} file(s))",
                status.other_bytes, status.other_entries_count
            );
        }
    }
    let (lifetime, lifetime_detail) = lock_status_label(&status.locks.lifetime);
    let (commit, commit_detail) = lock_status_label(&status.locks.commit);
    match lifetime_detail {
        Some(detail) => println!("lock.lifetime: {lifetime} ({detail})"),
        None => println!("lock.lifetime: {lifetime}"),
    }
    match commit_detail {
        Some(detail) => println!("lock.commit: {commit} ({detail})"),
        None => println!("lock.commit: {commit}"),
    }
    if legacy.exists {
        println!(
            "legacy.v1: {} ({} bytes)",
            legacy.path.display(),
            legacy.bytes
        );
    }
}

#[derive(Serialize)]
struct CacheCleanJson {
    schema_version: u32,
    status: &'static str,
    store: String,
    v2_busy: bool,
    bytes_before: u64,
    bytes_after: u64,
    bytes_removed: u64,
    heads_removed: usize,
    generations_removed: usize,
    blobs_removed: usize,
    outputs_removed: usize,
    fragments_removed: usize,
    tmp_files_removed: usize,
    other_removed: usize,
    legacy_v1_bytes_removed: u64,
    legacy_v1_bytes_after: u64,
    legacy_v1_pinned_preserved: usize,
    legacy_v1_unreadable_pins: usize,
}

fn cmd_clean(path: &Path, json: bool) {
    let package_root = discover_package_root(path);
    let v2_root = package_root.join(STORE_V2_RELATIVE_ROOT);
    let v1_root = package_root.join(STORE_RELATIVE_ROOT);

    let v2_store = V2Store::new(&v2_root);
    let mut v2_busy = false;
    let mut v2_report = radix::program::ir_cache::V2CleanReport::default();

    match v2_store.clean_all() {
        Ok(V2CleanOutcome::Completed(report)) => {
            v2_report = report;
        }
        Ok(V2CleanOutcome::Busy) => {
            v2_busy = true;
        }
        Err(err) => exit_for_v2_error(&err),
    }

    let mut v1_before = 0u64;
    let mut v1_after = 0u64;
    let mut v1_pinned = 0usize;
    let mut v1_unreadable = 0usize;
    if v1_root.exists() {
        match clean_ir_cache(&v1_root, Duration::ZERO) {
            Ok(report) => {
                v1_before = report.bytes_before;
                v1_after = report.bytes_after;
                v1_pinned = report.pinned_generations_preserved;
                v1_unreadable = report.unreadable_pins;
            }
            Err(err) => exit_for_maintenance_error(&err),
        }
    }

    let total_before = v2_report.bytes_before.saturating_add(v1_before);
    let total_after = v2_report.bytes_after.saturating_add(v1_after);
    let total_removed = total_before.saturating_sub(total_after);
    let v1_removed = v1_before.saturating_sub(v1_after);

    let status_label = if v2_busy {
        "busy"
    } else if total_before == 0 && v1_pinned == 0 && v1_unreadable == 0 {
        "already_clean"
    } else if v1_pinned > 0 || v1_unreadable > 0 {
        "cleaned_with_pins"
    } else {
        "cleaned"
    };

    if json {
        let payload = CacheCleanJson {
            schema_version: CACHE_JSON_SCHEMA_VERSION,
            status: status_label,
            store: v2_root.display().to_string(),
            v2_busy,
            bytes_before: total_before,
            bytes_after: total_after,
            bytes_removed: total_removed,
            heads_removed: v2_report.heads_removed,
            generations_removed: v2_report.generations_removed,
            blobs_removed: v2_report.blobs_removed,
            outputs_removed: v2_report.outputs_removed,
            fragments_removed: v2_report.fragments_removed,
            tmp_files_removed: v2_report.tmp_files_removed,
            other_removed: v2_report.other_removed,
            legacy_v1_bytes_removed: v1_removed,
            legacy_v1_bytes_after: v1_after,
            legacy_v1_pinned_preserved: v1_pinned,
            legacy_v1_unreadable_pins: v1_unreadable,
        };
        print_json(&payload);
    } else if v2_busy {
        eprintln!(
            "IR cache v2 is busy (active reader or writer holds lifetime.lock); nothing deleted in v2 ({v1_removed} legacy bytes removed)"
        );
    } else if total_before == 0 && v1_pinned == 0 && v1_unreadable == 0 {
        println!("IR cache already clean: {}", v2_root.display());
    } else if v1_pinned > 0 || v1_unreadable > 0 {
        println!(
            "cleaned IR cache: {total_removed} bytes removed ({total_after} bytes remaining; {v1_pinned} pinned legacy generation(s) preserved, {v1_unreadable} unreadable legacy pin(s) retained)"
        );
    } else {
        println!("cleaned IR cache: {total_removed} bytes removed ({total_after} bytes remaining)");
    }

    if v2_busy {
        faber_cli::exit_status::exit_with(faber_cli::exit_status::FAILURE);
    }
}

#[derive(Serialize)]
struct CacheGcJson {
    schema_version: u32,
    status: &'static str,
    store: String,
    budget_max_bytes: u64,
    bytes_before: u64,
    bytes_after: u64,
    bytes_removed: u64,
    heads_evicted: usize,
    generations_removed: usize,
    blobs_removed: usize,
    outputs_removed: usize,
    fragments_removed: usize,
    tmp_files_removed: usize,
    pending_reserved_bytes: u64,
    over_budget_due_to_head: bool,
}

fn cmd_gc(path: &Path, json: bool) {
    let package_root = discover_package_root(path);
    let v2_root = package_root.join(STORE_V2_RELATIVE_ROOT);
    let budget = faber_cli::package::ir_cache_control::resolve_storage_budget_from_env();
    let v2_store = V2Store::new(&v2_root);

    let (status_label, report) = if !v2_root.exists() {
        ("absent", radix::program::ir_cache::V2GcReport::default())
    } else {
        match v2_store.collect_garbage(budget) {
            Ok(V2GcOutcome::Completed(report)) => ("completed", report),
            Ok(V2GcOutcome::DeferredContended) => (
                "deferred_contended",
                radix::program::ir_cache::V2GcReport::default(),
            ),
            Err(err) => exit_for_v2_error(&err),
        }
    };

    let bytes_removed = report.bytes_before.saturating_sub(report.bytes_after);
    if json {
        let payload = CacheGcJson {
            schema_version: CACHE_JSON_SCHEMA_VERSION,
            status: status_label,
            store: v2_root.display().to_string(),
            budget_max_bytes: budget.max_bytes,
            bytes_before: report.bytes_before,
            bytes_after: report.bytes_after,
            bytes_removed,
            heads_evicted: report.heads_evicted,
            generations_removed: report.generations_removed,
            blobs_removed: report.blobs_removed,
            outputs_removed: report.outputs_removed,
            fragments_removed: report.fragments_removed,
            tmp_files_removed: report.tmp_files_removed,
            pending_reserved_bytes: report.pending_reserved_bytes,
            over_budget_due_to_head: report.over_budget_due_to_head,
        };
        print_json(&payload);
        return;
    }

    match status_label {
        "absent" => println!("IR cache store absent: {}", v2_root.display()),
        "deferred_contended" => {
            println!("IR cache GC deferred: active reader or writer holds lifetime.lock");
        }
        _ => {
            println!(
                "IR cache GC complete: {} -> {} bytes ({bytes_removed} removed; evicted {} head(s), {} generation(s), {} blob(s), {} output(s), {} fragment(s), {} tmp)",
                report.bytes_before,
                report.bytes_after,
                report.heads_evicted,
                report.generations_removed,
                report.blobs_removed,
                report.outputs_removed,
                report.fragments_removed,
                report.tmp_files_removed,
            );
            if report.over_budget_due_to_head {
                println!(
                    "note: store remains over {} bytes budget due to protected head(s) or reservations",
                    budget.max_bytes
                );
            }
        }
    }
}

fn cmd_doctor(path: &Path, json: bool) {
    let package_root = discover_package_root(path);
    let report = cache_doctor::audit_cache(&package_root);
    if json {
        print_json(&report);
    } else {
        cache_doctor::print_report_text(&report);
    }
    if report.root_unsafe {
        faber_cli::exit_status::exit_data_error();
    }
    if report.error_count > 0 {
        faber_cli::exit_status::exit_with(faber_cli::exit_status::FAILURE);
    }
}

fn print_json(value: &impl Serialize) {
    match serde_json::to_string_pretty(value) {
        Ok(text) => println!("{text}"),
        Err(err) => {
            eprintln!("error: failed to serialize cache JSON output: {err}");
            faber_cli::exit_status::exit_software();
        }
    }
}

/// Clean legacy `<store_root>` (including `outputs/`) while holding `commit.lock` and honoring
/// pins.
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
        let mut total = CleanHookReport::default();
        let outputs_report =
            clean_outputs_locked(canonical_root, all_unpinned, stale_tmp_age, now)?;
        total = combine_hook_reports(total, outputs_report);

        let frags_report = clean_wasm_fragments_locked(canonical_root, all_unpinned)?;
        total = combine_hook_reports(total, frags_report);

        let check_report =
            clean_child_store_locked(canonical_root, CHECK_DIR_NAME, stale_tmp_age, now)?;
        total = combine_hook_reports(total, check_report);

        let test_report =
            clean_child_store_locked(canonical_root, TEST_DIR_NAME, stale_tmp_age, now)?;
        total = combine_hook_reports(total, test_report);

        if all_unpinned {
            prune_empty_blobs_shards(canonical_root);
        }
        Ok(total)
    })?;
    Ok(report)
}

fn combine_hook_reports(a: CleanHookReport, b: CleanHookReport) -> CleanHookReport {
    CleanHookReport {
        bytes_removed: a.bytes_removed.saturating_add(b.bytes_removed),
        bytes_remaining: a.bytes_remaining.saturating_add(b.bytes_remaining),
    }
}

/// Measure total bytes in `<cache_root>/wasm-fragments` without creating directories or following
/// symlinks.
#[cfg(test)]
pub(super) fn measure_wasm_fragments_bytes_if_exists(
    cache_root: &Path,
) -> Result<u64, MaintenanceError> {
    let Some(canonical_root) = canonical_existing_root_if_dir(cache_root)? else {
        return Ok(0);
    };
    let hook = clean_wasm_fragments_locked(&canonical_root, false)?;
    Ok(hook.bytes_remaining)
}

/// Evict oldest-mtime L3 `.fwlf` (and `.fwlf.tmp-*`) files under `<cache_root>/wasm-fragments`
/// until total fragment bytes are at or below `max_bytes`. Symlinks and unexpected files are never
/// followed or removed. Returns the remaining fragment byte count.
#[cfg(test)]
pub(super) fn trim_wasm_fragments_to_budget(
    cache_root: &Path,
    max_bytes: u64,
) -> Result<u64, MaintenanceError> {
    let Some(canonical_root) = canonical_existing_root_if_dir(cache_root)? else {
        return Ok(0);
    };
    let frags_dir = canonical_root.join(WASM_FRAGMENTS_DIR_NAME);
    if !check_contained_dir(&frags_dir, &canonical_root, &frags_dir)? {
        return Ok(0);
    }
    let (mut entries, emitter_dirs) = collect_wasm_fragment_files(&frags_dir, &canonical_root)?;
    let mut total_bytes: u64 = entries
        .iter()
        .fold(0u64, |acc, entry| acc.saturating_add(entry.byte_len));
    if total_bytes <= max_bytes {
        return Ok(total_bytes);
    }
    entries.sort_by(|left, right| {
        left.modified
            .cmp(&right.modified)
            .then_with(|| left.path.cmp(&right.path))
    });
    for entry in entries {
        if total_bytes <= max_bytes {
            break;
        }
        if remove_regular_file_if_present(&entry.path)? {
            total_bytes = total_bytes.saturating_sub(entry.byte_len);
        }
    }
    for dir in emitter_dirs {
        remove_dir_if_empty(&dir);
    }
    remove_dir_if_empty(&frags_dir);
    Ok(total_bytes)
}

#[cfg(test)]
fn canonical_existing_root_if_dir(cache_root: &Path) -> Result<Option<PathBuf>, MaintenanceError> {
    let meta = match fs::symlink_metadata(cache_root) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(io_error(cache_root, "lstat cache root", &err)),
    };
    if !meta.file_type().is_dir() && !meta.file_type().is_symlink() {
        return Err(MaintenanceError::UnsafePath {
            path: cache_root.to_path_buf(),
            detail: "IR cache root is not a directory".to_owned(),
        });
    }
    match fs::canonicalize(cache_root) {
        Ok(path) => Ok(Some(path)),
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(None),
        Err(err) => Err(io_error(cache_root, "canonicalize cache root", &err)),
    }
}

struct FragmentFileEntry {
    path: PathBuf,
    byte_len: u64,
    #[cfg(test)]
    modified: SystemTime,
}

fn collect_wasm_fragment_files(
    frags_dir: &Path,
    canonical_store_root: &Path,
) -> Result<(Vec<FragmentFileEntry>, Vec<PathBuf>), MaintenanceError> {
    let mut files = Vec::new();
    let mut emitter_dirs = Vec::new();
    let emitters =
        fs::read_dir(frags_dir).map_err(|err| io_error(frags_dir, "read wasm-fragments", &err))?;
    for emitter_res in emitters {
        let emitter_entry = match emitter_res {
            Ok(entry) => entry,
            Err(err) if err.kind() == ErrorKind::NotFound => continue,
            Err(err) => return Err(io_error(frags_dir, "iterate wasm-fragments", &err)),
        };
        let emitter_name = emitter_entry.file_name();
        let Some(emitter_str) = emitter_name.to_str() else {
            continue;
        };
        if !is_sha256_hex_name(emitter_str) {
            continue;
        }
        let emitter_dir = frags_dir.join(&emitter_name);
        if !check_contained_dir(&emitter_dir, canonical_store_root, &emitter_dir)? {
            continue;
        }
        emitter_dirs.push(emitter_dir.clone());
        let dir_entries = fs::read_dir(&emitter_dir)
            .map_err(|err| io_error(&emitter_dir, "read wasm-fragments emitter dir", &err))?;
        for file_res in dir_entries {
            let file_entry = match file_res {
                Ok(entry) => entry,
                Err(err) if err.kind() == ErrorKind::NotFound => continue,
                Err(err) => {
                    return Err(io_error(
                        &emitter_dir,
                        "iterate wasm-fragments emitter dir",
                        &err,
                    ));
                }
            };
            let file_name = file_entry.file_name();
            let Some(name_str) = file_name.to_str() else {
                continue;
            };
            if !is_wasm_fragment_file_name(name_str) {
                continue;
            }
            let path = emitter_dir.join(&file_name);
            let Some(meta) = inspect_contained_regular_file(&path, canonical_store_root, &path)?
            else {
                continue;
            };
            files.push(FragmentFileEntry {
                path,
                byte_len: meta.len(),
                #[cfg(test)]
                modified: meta.modified().unwrap_or(UNIX_EPOCH),
            });
        }
    }
    Ok((files, emitter_dirs))
}

fn clean_wasm_fragments_locked(
    canonical_store_root: &Path,
    all_unpinned: bool,
) -> Result<CleanHookReport, MaintenanceError> {
    let frags_dir = canonical_store_root.join(WASM_FRAGMENTS_DIR_NAME);
    if !check_contained_dir(&frags_dir, canonical_store_root, &frags_dir)? {
        return Ok(CleanHookReport::default());
    }
    let (files, emitter_dirs) = collect_wasm_fragment_files(&frags_dir, canonical_store_root)?;
    let mut bytes_removed = 0u64;
    let mut bytes_remaining = 0u64;
    for file in files {
        if all_unpinned && remove_regular_file_if_present(&file.path)? {
            bytes_removed = bytes_removed.saturating_add(file.byte_len);
        } else {
            bytes_remaining = bytes_remaining.saturating_add(file.byte_len);
        }
    }
    if all_unpinned {
        for dir in emitter_dirs {
            remove_dir_if_empty(&dir);
        }
        remove_dir_if_empty(&frags_dir);
    }
    Ok(CleanHookReport {
        bytes_removed,
        bytes_remaining,
    })
}

fn clean_child_store_locked(
    canonical_store_root: &Path,
    child_name: &str,
    stale_tmp_age: Duration,
    now: SystemTime,
) -> Result<CleanHookReport, MaintenanceError> {
    let child_dir = canonical_store_root.join(child_name);
    if !check_contained_dir(&child_dir, canonical_store_root, &child_dir)? {
        return Ok(CleanHookReport::default());
    }
    let child_store = GenerationStore::new(&child_dir);
    let report = clean_store_at_with_hook(
        &child_store,
        stale_tmp_age,
        now,
        |canonical_child, child_unpinned| {
            if child_unpinned {
                prune_empty_blobs_shards(canonical_child);
            }
            Ok(CleanHookReport::default())
        },
    )?;
    Ok(CleanHookReport {
        bytes_removed: report.bytes_before.saturating_sub(report.bytes_after),
        bytes_remaining: report.bytes_after,
    })
}

/// Measure total bytes in `<cache_root>/outputs` (`index/`, `blobs/`, and `tmp/`) without
/// creating directories or following symlinks.
#[cfg(test)]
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

fn is_sha256_hex_name(name: &str) -> bool {
    name.len() == SHA256_HEX_LEN
        && name
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn is_wasm_fragment_file_name(name: &str) -> bool {
    has_extension(name, WASM_FRAGMENT_EXTENSION) || name.contains(WASM_FRAGMENT_TMP_MARKER)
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

#[cfg(test)]
#[path = "cache_test.rs"]
mod cache_test;
