//! Deterministic subprocess sharding for parallel `baseline` capture.
//!
//! Each shard runs in an isolated child process so process-global library-home state in
//! `faber-package` cannot race across threads, then the parent merges shard outputs and checks
//! for exact path coverage and zero blob collisions.

use crate::native_roundtrip::inventory::InventoryEntry;
use crate::native_roundtrip::reference::{
    find_repo_root, resolve_cases_root, resolve_library_home,
};
use crate::native_roundtrip::snapshot::{
    BaselineResultRow, capture_single_row, parse_jsonl, serialize_jsonl,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

const SHARD_ROWS_FILE: &str = "rows.jsonl";
const SHARD_TIMINGS_FILE: &str = "timings.json";

/// Options for executing a single deterministic baseline worker shard.
#[derive(Debug, Clone)]
pub struct BaselineShardOptions {
    /// Path to the corpus suite directory (must contain `corpus.toml`).
    pub suite: PathBuf,
    /// Path to the precomputed `manifest.jsonl` written by the parent process.
    pub manifest: PathBuf,
    /// Output directory for this shard's `rows.jsonl`, `timings.json`, and `blobs/`.
    pub out_dir: PathBuf,
    /// Zero-based shard index (`0 <= shard_index < shard_count`).
    pub shard_index: usize,
    /// Total number of shards (`>= 1`).
    pub shard_count: usize,
    /// Optional library-home override (defaults to `<repo_root>/native`).
    pub library_home: Option<PathBuf>,
}

/// Execute one deterministic stride slice (`index % shard_count == shard_index`) of `manifest`.
///
/// # Errors
///
/// Fails closed on invalid shard bounds, missing inputs, duplicate paths, blob collisions, or I/O
/// errors.
pub fn run_baseline_shard(options: &BaselineShardOptions) -> Result<usize, String> {
    if options.shard_count == 0 {
        return Err("shard_count must be >= 1".to_owned());
    }
    if options.shard_index >= options.shard_count {
        return Err(format!(
            "shard_index {} out of range for shard_count {}",
            options.shard_index, options.shard_count
        ));
    }

    let suite_abs = fs::canonicalize(&options.suite)
        .map_err(|error| format!("cannot resolve suite {}: {error}", options.suite.display()))?;
    let repo_root = find_repo_root(&suite_abs).ok_or_else(|| {
        format!(
            "suite {} must reside inside a Git repository checkout for baseline capture",
            suite_abs.display()
        )
    })?;
    let cases_root_abs = resolve_cases_root(&suite_abs)?;
    let library_home_abs = resolve_library_home(Some(&repo_root), options.library_home.as_deref())?;

    let manifest_bytes = fs::read(&options.manifest).map_err(|error| {
        format!(
            "cannot read manifest {}: {error}",
            options.manifest.display()
        )
    })?;
    let entries: Vec<InventoryEntry> = parse_jsonl(&manifest_bytes, "manifest.jsonl")?;

    let mut rows = Vec::new();
    let mut blobs: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut timings: BTreeMap<String, u64> = BTreeMap::new();

    for (index, inv) in entries.iter().enumerate() {
        if index % options.shard_count != options.shard_index {
            continue;
        }
        let case_started = Instant::now();
        let (row, row_blobs) =
            capture_single_row(inv, Some(&repo_root), &cases_root_abs, &library_home_abs)?;
        let elapsed = u64::try_from(case_started.elapsed().as_millis()).unwrap_or(u64::MAX);
        timings.insert(inv.path.clone(), elapsed);
        merge_blobs(&mut blobs, row_blobs)?;
        rows.push(row);
    }

    fs::create_dir_all(&options.out_dir).map_err(|error| {
        format!(
            "cannot create shard output directory {}: {error}",
            options.out_dir.display()
        )
    })?;
    write_blobs(&options.out_dir, &blobs)?;

    let rows_bytes = serialize_jsonl(&rows, "shard result row")?;
    fs::write(options.out_dir.join(SHARD_ROWS_FILE), rows_bytes)
        .map_err(|error| format!("cannot write shard {SHARD_ROWS_FILE}: {error}"))?;

    let timings_json = serde_json::to_vec(&timings)
        .map_err(|error| format!("cannot serialize shard {SHARD_TIMINGS_FILE}: {error}"))?;
    fs::write(options.out_dir.join(SHARD_TIMINGS_FILE), timings_json)
        .map_err(|error| format!("cannot write shard {SHARD_TIMINGS_FILE}: {error}"))?;

    Ok(rows.len())
}

/// Spawn `shard_count` child `baseline-shard` processes, wait for all of them, and merge their
/// rows, blobs, and timings deterministically.
pub(crate) fn run_parallel_shards(
    runner_exe: &Path,
    suite_abs: &Path,
    library_home_abs: &Path,
    manifest_bytes: &[u8],
    expected_entries: &[InventoryEntry],
    shard_count: usize,
    stage_parent: &Path,
) -> Result<
    (
        Vec<BaselineResultRow>,
        BTreeMap<String, Vec<u8>>,
        BTreeMap<String, u64>,
    ),
    String,
> {
    let temp = tempfile::Builder::new()
        .prefix(".native-roundtrip-shards-")
        .tempdir_in(stage_parent)
        .map_err(|error| {
            format!(
                "cannot create shard temp directory in {}: {error}",
                stage_parent.display()
            )
        })?;
    let manifest_path = temp.path().join("manifest.jsonl");
    fs::write(&manifest_path, manifest_bytes)
        .map_err(|error| format!("cannot write shared manifest.jsonl: {error}"))?;

    let mut children = Vec::with_capacity(shard_count);
    for shard_index in 0..shard_count {
        let shard_dir = temp.path().join(format!("shard-{shard_index:03}"));
        let child = Command::new(runner_exe)
            .arg("baseline-shard")
            .arg("--suite")
            .arg(suite_abs)
            .arg("--manifest")
            .arg(&manifest_path)
            .arg("--out")
            .arg(&shard_dir)
            .arg("--shard-index")
            .arg(shard_index.to_string())
            .arg("--shard-count")
            .arg(shard_count.to_string())
            .arg("--library-home")
            .arg(library_home_abs)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|error| {
                format!("failed to spawn baseline-shard {shard_index}/{shard_count}: {error}")
            })?;
        children.push((shard_index, shard_dir, child));
    }

    let mut shard_dirs = Vec::with_capacity(shard_count);
    let mut first_error: Option<String> = None;
    for (shard_index, shard_dir, child) in children {
        match child.wait_with_output() {
            Ok(output) if output.status.success() => {
                shard_dirs.push(shard_dir);
            }
            Ok(output) => {
                if first_error.is_none() {
                    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
                    first_error = Some(format!(
                        "baseline-shard {shard_index}/{shard_count} exited with {}: {stderr}",
                        output.status
                    ));
                }
            }
            Err(error) => {
                if first_error.is_none() {
                    first_error = Some(format!(
                        "failed waiting for baseline-shard {shard_index}/{shard_count}: {error}"
                    ));
                }
            }
        }
    }
    if let Some(error) = first_error {
        return Err(error);
    }

    let mut rows = Vec::with_capacity(expected_entries.len());
    let mut blobs: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut timings: BTreeMap<String, u64> = BTreeMap::new();
    let mut seen_paths = BTreeSet::new();

    for shard_dir in shard_dirs {
        let rows_bytes = fs::read(shard_dir.join(SHARD_ROWS_FILE)).map_err(|error| {
            format!(
                "cannot read {}/{SHARD_ROWS_FILE}: {error}",
                shard_dir.display()
            )
        })?;
        let shard_rows: Vec<BaselineResultRow> = parse_jsonl(&rows_bytes, SHARD_ROWS_FILE)?;

        let timings_bytes = fs::read(shard_dir.join(SHARD_TIMINGS_FILE)).map_err(|error| {
            format!(
                "cannot read {}/{SHARD_TIMINGS_FILE}: {error}",
                shard_dir.display()
            )
        })?;
        let shard_timings: BTreeMap<String, u64> =
            serde_json::from_slice(&timings_bytes).map_err(|error| {
                format!(
                    "invalid JSON in {}/{SHARD_TIMINGS_FILE}: {error}",
                    shard_dir.display()
                )
            })?;
        timings.extend(shard_timings);

        for row in shard_rows {
            if !seen_paths.insert(row.path.clone()) {
                return Err(format!(
                    "duplicate baseline path returned across shards: {}",
                    row.path
                ));
            }
            for rel in referenced_blob_paths(&row) {
                let bytes = fs::read(shard_dir.join(&rel)).map_err(|error| {
                    format!(
                        "cannot read shard blob {}/{rel}: {error}",
                        shard_dir.display()
                    )
                })?;
                insert_blob(&mut blobs, rel, bytes)?;
            }
            rows.push(row);
        }
    }

    if rows.len() != expected_entries.len() {
        return Err(format!(
            "merged shard row count {} does not match manifest count {}",
            rows.len(),
            expected_entries.len()
        ));
    }
    for inv in expected_entries {
        if !seen_paths.contains(&inv.path) {
            return Err(format!(
                "merged shards missing expected manifest path: {}",
                inv.path
            ));
        }
    }

    Ok((rows, blobs, timings))
}

fn merge_blobs(
    target: &mut BTreeMap<String, Vec<u8>>,
    new_blobs: Vec<(String, Vec<u8>)>,
) -> Result<(), String> {
    for (rel, bytes) in new_blobs {
        insert_blob(target, rel, bytes)?;
    }
    Ok(())
}

fn insert_blob(
    target: &mut BTreeMap<String, Vec<u8>>,
    rel: String,
    bytes: Vec<u8>,
) -> Result<(), String> {
    if let Some(existing) = target.get(&rel)
        && *existing != bytes
    {
        return Err(format!("content-addressed blob collision for {rel}"));
    }
    target.entry(rel).or_insert(bytes);
    Ok(())
}

fn write_blobs(out_dir: &Path, blobs: &BTreeMap<String, Vec<u8>>) -> Result<(), String> {
    for (rel, bytes) in blobs {
        let dest = out_dir.join(rel);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|error| {
                format!("cannot create blob directory {}: {error}", parent.display())
            })?;
        }
        fs::write(&dest, bytes)
            .map_err(|error| format!("cannot write blob {}: {error}", dest.display()))?;
    }
    Ok(())
}

fn referenced_blob_paths(row: &BaselineResultRow) -> Vec<String> {
    let mut out = Vec::new();
    for blob in [
        row.raw_program.as_ref(),
        row.raw_test.as_ref(),
        row.reconstructed.as_ref(),
        row.canonical.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        out.push(blob.blob.clone());
    }
    out
}
