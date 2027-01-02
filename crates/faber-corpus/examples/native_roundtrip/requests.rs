//! Adapter wiring `native_roundtrip requests --baseline DIR --out DIR` to B1 `protocol`.

use super::common::{
    load_verified_baseline, reference_provider_info, resolve_library_home_dir,
    resolve_suite_root_for_baseline,
};
use faber_corpus::native_roundtrip::protocol::{
    RESPONSES_FILE, export_batch_workspace, export_reference_responses,
};
use std::fs::{self, File};
use std::path::{Path, PathBuf};

/// Arguments for the `requests` CLI subcommand.
#[derive(Debug, Clone)]
pub struct RequestsArgs {
    /// Persisted Phase A baseline snapshot directory.
    pub baseline: PathBuf,
    /// Fresh output directory for the clean oracle-free worker workspace.
    pub out: PathBuf,
    /// Optional explicit suite root containing `corpus.toml` (defaults to `<repo_root>/<suite>`).
    pub suite_root: Option<PathBuf>,
    /// Optional explicit library home (defaults to `<repo_root>/native`).
    pub library_home: Option<PathBuf>,
    /// Optional separate directory where an independent Rust reference control `responses.jsonl`
    /// is exported (never placed inside the worker workspace `--out`).
    pub control_out: Option<PathBuf>,
    /// Optional provider name override for `--control-out`.
    pub provider_name: Option<String>,
    /// Optional provider version override for `--control-out`.
    pub provider_version: Option<String>,
    /// Optional provider revision override for `--control-out`.
    pub provider_revision: Option<String>,
}

/// Summary printed after `requests` completes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestsReport {
    /// Clean worker workspace directory.
    pub workspace_dir: PathBuf,
    /// Number of exported cases.
    pub case_count: usize,
    /// Order-independent B1 `batch_digest`.
    pub batch_digest: String,
    /// Source baseline `manifest_sha256`.
    pub manifest_sha256: String,
    /// Content digest of the exported `context/` tree.
    pub library_context_sha256: String,
    /// Path to the optional exported control `responses.jsonl`, if requested.
    pub control_responses_path: Option<PathBuf>,
}

/// Execute `requests`: verify baseline offline, export a clean oracle-free B1 worker workspace,
/// and optionally export independent Rust reference control responses into a separate directory.
///
/// # Errors
///
/// Fails closed if the baseline fails offline verification, `--out` already exists, `--control-out`
/// overlaps `--out` or already exists, inputs fail containment/SHA checks, or export fails.
pub fn run_requests(args: &RequestsArgs) -> Result<RequestsReport, String> {
    let loaded = load_verified_baseline(&args.baseline)?;
    let suite_root =
        resolve_suite_root_for_baseline(&loaded.metadata, &loaded.dir, args.suite_root.as_deref())?;
    let library_home =
        resolve_library_home_dir(&loaded.dir, Some(&suite_root), args.library_home.as_deref())?;

    if let Some(control_dir) = args.control_out.as_deref() {
        ensure_control_out_separate(&args.out, control_dir)?;
    }

    let exported = export_batch_workspace(
        &loaded.manifest,
        &suite_root,
        &library_home,
        &args.out,
        &loaded.metadata.manifest_sha256,
    )?;

    let control_responses_path = if let Some(control_dir) = args.control_out.as_deref() {
        fs::create_dir_all(control_dir).map_err(|error| {
            format!(
                "cannot create control output directory {}: {error}",
                control_dir.display()
            )
        })?;
        let responses_path = control_dir.join(RESPONSES_FILE);
        let file = File::create(&responses_path).map_err(|error| {
            format!(
                "cannot create control responses file {}: {error}",
                responses_path.display()
            )
        })?;
        let provider = reference_provider_info(
            &loaded.metadata,
            args.provider_name.as_deref(),
            args.provider_version.as_deref(),
            args.provider_revision.as_deref(),
        );
        export_reference_responses(
            &exported.batch,
            &loaded.results,
            &loaded.dir,
            &provider,
            file,
        )?;
        Some(responses_path)
    } else {
        None
    };

    Ok(RequestsReport {
        workspace_dir: exported.workspace_dir,
        case_count: exported.batch.end.case_count,
        batch_digest: exported.batch.end.batch_digest,
        manifest_sha256: exported.batch.end.manifest_sha256,
        library_context_sha256: exported.batch.end.library_context_sha256,
        control_responses_path,
    })
}

fn ensure_control_out_separate(workspace_out: &Path, control_out: &Path) -> Result<(), String> {
    if fs::symlink_metadata(control_out).is_ok() {
        return Err(format!(
            "refusing to overwrite existing --control-out path: {}",
            control_out.display()
        ));
    }
    let cwd = std::env::current_dir()
        .map_err(|error| format!("cannot resolve current directory: {error}"))?;
    let ws_abs = if workspace_out.is_absolute() {
        workspace_out.to_path_buf()
    } else {
        cwd.join(workspace_out)
    };
    let ctrl_abs = if control_out.is_absolute() {
        control_out.to_path_buf()
    } else {
        cwd.join(control_out)
    };
    if ctrl_abs == ws_abs || ctrl_abs.starts_with(&ws_abs) || ws_abs.starts_with(&ctrl_abs) {
        return Err(format!(
            "--control-out ({}) must be strictly separate from worker workspace --out ({})",
            control_out.display(),
            workspace_out.display()
        ));
    }
    Ok(())
}
