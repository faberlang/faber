//! Content-addressed L1 cache for final emitted package artifacts (`#606`).
//!
//! Stores verified plugin outputs inside `<package_root>/target/faber/ir/v1/outputs/` using the
//! existing [`BlobStore`] primitives, keyed on:
//!
//! - [`ExactPackageKey::derivation_digest`] (package identity, route, negotiated capabilities,
//!   complete on-disk input inventory, and effective policy fingerprint),
//! - the SHA-256 digest of the exact emitter executable bytes, and
//! - normalized [`OutputTargetOptions`] (target, route, verb, bundle mode, runnable flag,
//!   extension, library flag, browser glue flag, entry filename, and experimental BFAB flag).
//!
//! Isolation & fail-closed invariants:
//! - Lives in a dedicated `outputs/` subtree beside `generations/` so `GenerationManifest`'s
//!   HIR-only / no-`\0asm` invariant and `collect_garbage` reachability stay completely intact.
//! - Uses [`radix::program::ir_cache::BlobDurability::DisposableCache`] (zero `sync_all` / `sync_data` calls) while
//!   strictly preserving publication order: immutable blobs -> record blob -> index pointer via
//!   atomic `create_new` staging and `rename`.
//! - Both the [`EmittedOutputRecord`] metadata JSON and every emitted file blob (or `build-files`
//!   JSON stdout blob) are stored as immutable content-addressed blobs verified via
//!   [`BlobStore::read_verified`] before any output file is materialized.
//! - Materializing L1 outputs attempts an independent copy-on-write clone (`clonefile` with
//!   `CLONE_NOFOLLOW` on macOS APFS, `ioctl(FICLONE)` on Linux) and verifies the clone's digest
//!   and distinct inode, falling back cleanly to a verified regular copy. Cache blobs are
//!   **never** hardlinked to mutable user outputs.
//! - Any missing, zero-byte, torn, symlinked, escaping, mismatched, or corrupt index/record/blob
//!   fails closed to a normal miss (never returning unverified bytes and never failing a valid
//!   build on cache I/O errors).
//!
//! **Trust boundary:** Integrity digests protect against accidental corruption, truncation, and
//! reordered persistence inside a trusted local checkout; they do not protect against an
//! adversary with write access to the checkout or cache directory.

use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(test)]
use radix::program::ir_cache::{BLOB_EXTENSION, BLOBS_DIR_NAME};
use radix::program::ir_cache::{
    BlobMissReason, BlobReadOutcome, BlobStore, BlobVerifyOutcome, ENVELOPE_MAGIC,
    PackageRouteKind, PayloadDigest, PayloadEncoding, Sha256Hex, V2HeadRoute, V2Store,
    encode_v2_envelope,
};
use serde::{Deserialize, Serialize};

pub(super) use super::cache::{OUTPUT_INDEX_DIR_NAME, OUTPUT_TMP_DIR_NAME, OUTPUTS_DIR_NAME};
use super::emitter_plugin::Failure;
use super::phase_counts;

/// Schema version for [`EmittedOutputKey`], [`EmittedOutputRecord`], and [`OutputIndexPointer`].
pub(super) const EMITTED_OUTPUT_SCHEMA_VERSION: u32 = 1;

const OUTPUT_INDEX_EXTENSION: &str = "json";
const OUTPUT_KEY_DOMAIN_V1: &[u8] = b"faber.ir-cache.emitted-output-key.v1\0";
const OUTPUT_RECORD_DOMAIN_V1: &[u8] = b"faber.ir-cache.emitted-output-record.v1\0";
const HASH_READ_BUFFER_LEN: usize = 64 * 1024;
const MAX_INDEX_BYTES: u64 = 64 * 1024;
const MAX_TEMP_CREATE_ATTEMPTS: usize = 1024;

static INDEX_STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

/// Normalized output-shaping options bound into [`EmittedOutputKey`].
#[allow(clippy::struct_excessive_bools)] // WHY: each boolean is an independent output flag affecting emitted bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct OutputTargetOptions {
    /// Canonical external target name (for example `"wasm"`).
    pub(super) target: String,
    /// Driver route kind (`Build` or `Emit`).
    pub(super) route: PackageRouteKind,
    /// Negotiated plugin verb (`"build"`, `"emit"`, or `"build-files"`).
    pub(super) verb: String,
    /// Whether the plugin returns a JSON `build-files` bundle instead of raw artifact bytes.
    pub(super) files_bundle: bool,
    /// Whether the build was requested as a runnable artifact.
    pub(super) runnable: bool,
    /// Negotiated output extension (empty string if none).
    pub(super) output_extension: String,
    /// Whether `--library` was requested.
    pub(super) emit_library: bool,
    /// Whether companion Wasm `browser.mjs` glue is generated alongside the `.wasm` artifact.
    pub(super) browser_glue: bool,
    /// Basename of the primary build artifact when known (embedded in `browser.mjs` glue).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) entry_file_name: Option<String>,
    /// Whether `--experimental-bfab` was active.
    pub(super) experimental_bfab: bool,
    /// Whether `--with-tests` test emission was requested.
    #[serde(default)]
    pub(super) with_tests: bool,
    /// Domain-separated SHA-256 fingerprint of the ordered HIR pass pipeline (`None` when zero passes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) pass_pipeline_fingerprint: Option<Sha256Hex>,
}

impl OutputTargetOptions {
    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.target);
        hash_len_prefixed_str(hasher, self.route.as_str());
        hash_len_prefixed_str(hasher, &self.verb);
        hasher.update(&[
            u8::from(self.files_bundle),
            u8::from(self.runnable),
            u8::from(self.emit_library),
            u8::from(self.browser_glue),
            u8::from(self.experimental_bfab),
            u8::from(self.with_tests),
        ]);
        hash_len_prefixed_str(hasher, &self.output_extension);
        match &self.entry_file_name {
            Some(name) => {
                hasher.update(&[1]);
                hash_len_prefixed_str(hasher, name);
            }
            None => hasher.update(&[0]),
        }
        // Preserve zero-pass key digests byte-for-byte when `pass_pipeline_fingerprint` is `None`.
        if let Some(fingerprint) = &self.pass_pipeline_fingerprint {
            hasher.update(&[1]);
            hash_len_prefixed_str(hasher, fingerprint.as_str());
        }
    }
}

/// Complete L1 cache lookup key binding `ExactPackageKey`, emitter binary digest, and target options.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct EmittedOutputKey {
    /// Contract schema version ([`EMITTED_OUTPUT_SCHEMA_VERSION`]).
    pub(super) schema_version: u32,
    /// Combined derivation digest of the verified `ExactPackageKey`.
    pub(super) exact_key_digest: Sha256Hex,
    /// SHA-256 hex digest of the exact emitter executable bytes.
    pub(super) emitter_sha256: Sha256Hex,
    /// Output-shaping target and flag options.
    pub(super) options: OutputTargetOptions,
    /// Domain-separated SHA-256 digest over all fields above.
    pub(super) digest: Sha256Hex,
}

impl EmittedOutputKey {
    /// Derive a canonical [`EmittedOutputKey`] from its bound components.
    pub(super) fn compute(
        exact_key_digest: Sha256Hex,
        emitter_sha256: Sha256Hex,
        options: OutputTargetOptions,
    ) -> Result<Self, String> {
        let digest = compute_output_key_digest(
            EMITTED_OUTPUT_SCHEMA_VERSION,
            &exact_key_digest,
            &emitter_sha256,
            &options,
        )?;
        Ok(Self {
            schema_version: EMITTED_OUTPUT_SCHEMA_VERSION,
            exact_key_digest,
            emitter_sha256,
            options,
            digest,
        })
    }

    /// Verify schema version, embedded digests, and recomputed key digest.
    pub(super) fn verify_integrity(&self) -> Result<(), String> {
        if self.schema_version != EMITTED_OUTPUT_SCHEMA_VERSION {
            return Err(format!(
                "unsupported emitted output key schema version {} (expected {EMITTED_OUTPUT_SCHEMA_VERSION})",
                self.schema_version
            ));
        }
        self.exact_key_digest
            .validate("emitted_output.key.exact_key_digest")
            .map_err(|err| err.to_string())?;
        self.emitter_sha256
            .validate("emitted_output.key.emitter_sha256")
            .map_err(|err| err.to_string())?;
        self.digest
            .validate("emitted_output.key.digest")
            .map_err(|err| err.to_string())?;
        if let Some(fingerprint) = &self.options.pass_pipeline_fingerprint {
            fingerprint
                .validate("emitted_output.key.options.pass_pipeline_fingerprint")
                .map_err(|err| err.to_string())?;
        }
        let expected = compute_output_key_digest(
            self.schema_version,
            &self.exact_key_digest,
            &self.emitter_sha256,
            &self.options,
        )?;
        if self.digest != expected {
            return Err(format!(
                "emitted output key digest mismatch: stored `{}`, expected `{expected}`",
                self.digest
            ));
        }
        Ok(())
    }
}

/// One immutable emitted file entry inside an [`EmittedOutputRecord`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct EmittedOutputFile {
    /// Validated relative output filename (flat basename or safe relative path).
    pub(super) rel_path: String,
    /// Content-addressed blob digest inside `<outputs>/blobs/`.
    pub(super) digest: PayloadDigest,
    /// Optional Unix permission mode applied on materialization (for example `0o700`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) unix_mode: Option<u32>,
}

impl EmittedOutputFile {
    fn validate(&self) -> Result<(), String> {
        validate_relative_output_path(&self.rel_path)?;
        self.digest
            .validate("emitted_output.file.digest.sha256")
            .map_err(|err| err.to_string())
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.rel_path);
        hash_payload_digest(hasher, &self.digest);
        match self.unix_mode {
            Some(mode) => {
                hasher.update(&[1]);
                hasher.update(&mode.to_be_bytes());
            }
            None => hasher.update(&[0]),
        }
    }
}

/// Versioned manifest describing a cached emitted artifact bundle stored as immutable blobs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct EmittedOutputRecord {
    /// Contract schema version ([`EMITTED_OUTPUT_SCHEMA_VERSION`]).
    pub(super) schema_version: u32,
    /// Bound L1 cache key (exact package key + emitter SHA-256 + output options).
    pub(super) key: EmittedOutputKey,
    /// Individual output files materialized directly into the build/emit destination.
    pub(super) files: Vec<EmittedOutputFile>,
    /// Verified raw JSON stdout blob for `build-files` bundle plugins.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) bundle_stdout: Option<PayloadDigest>,
    /// Relative path in `files` returned as the primary build artifact path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) primary_rel_path: Option<String>,
    /// Verified rendered stderr warning replay blob for warning-bearing L1 outputs (CLIF `#894`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) diagnostic_replay_stderr: Option<PayloadDigest>,
    /// Domain-separated SHA-256 digest over all fields above.
    pub(super) record_digest: Sha256Hex,
}

impl EmittedOutputRecord {
    /// Build and validate a new [`EmittedOutputRecord`] with its computed `record_digest`.
    #[cfg(test)]
    pub(super) fn build(
        key: EmittedOutputKey,
        files: Vec<EmittedOutputFile>,
        bundle_stdout: Option<PayloadDigest>,
        primary_rel_path: Option<String>,
    ) -> Result<Self, String> {
        Self::build_with_warning_replay(key, files, bundle_stdout, primary_rel_path, None)
    }

    /// Build and validate a new [`EmittedOutputRecord`] with an optional stderr warning replay blob.
    pub(super) fn build_with_warning_replay(
        key: EmittedOutputKey,
        files: Vec<EmittedOutputFile>,
        bundle_stdout: Option<PayloadDigest>,
        primary_rel_path: Option<String>,
        diagnostic_replay_stderr: Option<PayloadDigest>,
    ) -> Result<Self, String> {
        let record_digest = compute_output_record_digest(
            EMITTED_OUTPUT_SCHEMA_VERSION,
            &key,
            &files,
            bundle_stdout.as_ref(),
            primary_rel_path.as_deref(),
            diagnostic_replay_stderr.as_ref(),
        )?;
        let record = Self {
            schema_version: EMITTED_OUTPUT_SCHEMA_VERSION,
            key: key.clone(),
            files,
            bundle_stdout,
            primary_rel_path,
            diagnostic_replay_stderr,
            record_digest,
        };
        record.verify_integrity(&key)?;
        Ok(record)
    }

    /// Strictly validate schema version, key binding, path safety, uniqueness, digests, and hash.
    pub(super) fn verify_integrity(&self, expected_key: &EmittedOutputKey) -> Result<(), String> {
        if self.schema_version != EMITTED_OUTPUT_SCHEMA_VERSION {
            return Err(format!(
                "unsupported emitted output record schema version {} (expected {EMITTED_OUTPUT_SCHEMA_VERSION})",
                self.schema_version
            ));
        }
        self.key.verify_integrity()?;
        if &self.key != expected_key {
            return Err("emitted output record key mismatch".to_owned());
        }
        let mut seen = BTreeSet::new();
        for file in &self.files {
            file.validate()?;
            if !seen.insert(file.rel_path.to_ascii_lowercase()) {
                return Err(format!(
                    "duplicate emitted output file path `{}`",
                    file.rel_path
                ));
            }
        }
        if let Some(bundle) = &self.bundle_stdout {
            bundle
                .validate("emitted_output.bundle_stdout.sha256")
                .map_err(|err| err.to_string())?;
        }
        if let Some(replay) = &self.diagnostic_replay_stderr {
            replay
                .validate("emitted_output.diagnostic_replay_stderr.sha256")
                .map_err(|err| err.to_string())?;
        }
        if self.key.options.files_bundle {
            if self.bundle_stdout.is_none() {
                return Err("build-files emitted output record missing bundle_stdout".to_owned());
            }
        } else if self.files.is_empty() {
            return Err("emitted output record has no files".to_owned());
        }
        if let Some(primary) = &self.primary_rel_path {
            validate_relative_output_path(primary)?;
            if !seen.contains(&primary.to_ascii_lowercase()) {
                return Err(format!(
                    "primary emitted output path `{primary}` not present in record files"
                ));
            }
        }
        self.record_digest
            .validate("emitted_output.record_digest")
            .map_err(|err| err.to_string())?;
        let expected_digest = compute_output_record_digest(
            self.schema_version,
            &self.key,
            &self.files,
            self.bundle_stdout.as_ref(),
            self.primary_rel_path.as_deref(),
            self.diagnostic_replay_stderr.as_ref(),
        )?;
        if self.record_digest != expected_digest {
            return Err(format!(
                "emitted output record digest mismatch: stored `{}`, expected `{expected_digest}`",
                self.record_digest
            ));
        }
        Ok(())
    }
}

/// Atomic index pointer linking an output key digest to its immutable record blob digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct OutputIndexPointer {
    schema_version: u32,
    output_key_digest: Sha256Hex,
    record_blob_digest: PayloadDigest,
}

impl OutputIndexPointer {
    fn validate(&self, expected_key_digest: &Sha256Hex) -> Result<(), String> {
        if self.schema_version != EMITTED_OUTPUT_SCHEMA_VERSION {
            return Err(format!(
                "unsupported emitted output index schema version {} (expected {EMITTED_OUTPUT_SCHEMA_VERSION})",
                self.schema_version
            ));
        }
        self.output_key_digest
            .validate("emitted_output.index.output_key_digest")
            .map_err(|err| err.to_string())?;
        if &self.output_key_digest != expected_key_digest {
            return Err("emitted output index key digest mismatch".to_owned());
        }
        self.record_blob_digest
            .validate("emitted_output.index.record_blob_digest.sha256")
            .map_err(|err| err.to_string())
    }
}

/// Fully verified emitted output payload loaded from immutable blobs, ready for atomic materialization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct VerifiedEmittedOutput {
    pub(super) record: EmittedOutputRecord,
    pub(super) files: Vec<(EmittedOutputFile, Vec<u8>)>,
    /// Verified source blob paths matching `files` 1:1 for independent CoW clone materialization.
    pub(super) source_blob_paths: Vec<PathBuf>,
    pub(super) bundle_stdout: Option<Vec<u8>>,
    /// Verified rendered stderr warning replay bytes when present.
    pub(super) diagnostic_replay_stderr: Option<Vec<u8>>,
}

/// One raw file payload ready to be persisted into the L1 output cache.
#[derive(Debug, Clone, Copy)]
pub(super) struct OutputFileInput<'a> {
    pub(super) rel_path: &'a str,
    pub(super) bytes: &'a [u8],
    pub(super) unix_mode: Option<u32>,
}

/// Return the dedicated emitted-output store root (`<cache_root>/outputs`).
#[must_use]
pub(super) fn outputs_store_root(cache_root: &Path) -> PathBuf {
    cache_root.join(OUTPUTS_DIR_NAME)
}

/// Stream `exe_path` and compute its lowercase SHA-256 hex digest.
///
/// Follows executable symlinks intentionally so replacing a symlink target with a new emitter
/// binary changes the digest and invalidates cached outputs.
pub(super) fn compute_emitter_sha256(exe_path: &Path) -> Result<Sha256Hex, String> {
    let resolved_exe;
    let file_path = if faber_cli::emitter_protocol::in_process_emitter(exe_path).is_some() {
        resolved_exe = std::env::current_exe().map_err(|err| {
            format!(
                "cannot resolve current executable for in-process emitter `{}` hashing: {err}",
                exe_path.display()
            )
        })?;
        resolved_exe.as_path()
    } else {
        exe_path
    };
    let mut file = File::open(file_path).map_err(|err| {
        format!(
            "cannot open emitter executable `{}` for hashing: {err}",
            file_path.display()
        )
    })?;
    let mut hasher = handroll::Sha256::new();
    let mut buf = [0u8; HASH_READ_BUFFER_LEN];
    loop {
        let read = file.read(&mut buf).map_err(|err| {
            format!(
                "cannot read emitter executable `{}` for hashing: {err}",
                file_path.display()
            )
        })?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    Sha256Hex::parse("emitted_output.emitter_sha256", hasher.finalize_hex())
        .map_err(|err| err.to_string())
}

/// Outcome of validating one emitted-output index entry for `faber cache doctor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OutputIndexAuditStatus {
    /// Index, record, and every referenced blob are valid v2 `FBRB` entries.
    ValidV2,
    /// Index, record, and every referenced blob are intact, with at least one using the
    /// pre-`FBRB` raw blob format (benign staleness: misses and recomputes on build).
    LegacyRaw,
}

/// Validate one output index pointer, its referenced record blob, and every referenced output
/// artifact blob for `faber cache doctor` without mutating disk.
pub(super) fn validate_output_index_entry(
    outputs_root: &Path,
    canonical_outputs_root: &Path,
    index_path: &Path,
    expected_key_hex: &str,
) -> Result<OutputIndexAuditStatus, String> {
    let expected_key = Sha256Hex::parse("emitted_output.index.filename", expected_key_hex)
        .map_err(|err| err.to_string())?;
    let expected_index_path = canonical_outputs_root
        .join(OUTPUT_INDEX_DIR_NAME)
        .join(index_file_name(&expected_key));
    let Some(index_bytes) =
        read_contained_regular_file(index_path, canonical_outputs_root, &expected_index_path)?
    else {
        return Err("output index file disappeared during inspection".to_owned());
    };
    let pointer: OutputIndexPointer = serde_json::from_slice(&index_bytes)
        .map_err(|err| format!("invalid emitted output index JSON: {err}"))?;
    pointer.validate(&expected_key)?;

    let blob_store = BlobStore::new_v2(outputs_root);
    let raw_store = BlobStore::new(outputs_root);
    let mut legacy_raw_seen = false;
    let record_bytes = read_output_blob_for_doctor(
        &blob_store,
        &raw_store,
        &pointer.record_blob_digest,
        "emitted output record blob",
        &mut legacy_raw_seen,
    )?;
    let record: EmittedOutputRecord = serde_json::from_slice(&record_bytes)
        .map_err(|err| format!("invalid emitted output record JSON: {err}"))?;
    if record.key.digest != expected_key {
        return Err("emitted output record key digest does not match index filename".to_owned());
    }
    record.verify_integrity(&record.key)?;

    for file_record in &record.files {
        check_output_blob_for_doctor(
            &blob_store,
            &raw_store,
            &file_record.digest,
            &format!("emitted output blob for `{}`", file_record.rel_path),
            &mut legacy_raw_seen,
        )?;
    }
    if let Some(bundle_digest) = &record.bundle_stdout {
        check_output_blob_for_doctor(
            &blob_store,
            &raw_store,
            bundle_digest,
            "emitted output bundle_stdout blob",
            &mut legacy_raw_seen,
        )?;
    }
    if let Some(replay_digest) = &record.diagnostic_replay_stderr {
        check_output_blob_for_doctor(
            &blob_store,
            &raw_store,
            replay_digest,
            "emitted output diagnostic_replay_stderr blob",
            &mut legacy_raw_seen,
        )?;
    }
    Ok(if legacy_raw_seen {
        OutputIndexAuditStatus::LegacyRaw
    } else {
        OutputIndexAuditStatus::ValidV2
    })
}

fn read_output_blob_for_doctor(
    v2_store: &BlobStore,
    raw_store: &BlobStore,
    digest: &PayloadDigest,
    label: &str,
    legacy_raw_seen: &mut bool,
) -> Result<Vec<u8>, String> {
    match v2_store
        .read_verified(digest)
        .map_err(|err| err.to_string())?
    {
        BlobReadOutcome::Hit(bytes) => Ok(bytes),
        BlobReadOutcome::Miss(reason) => {
            if matches!(reason, BlobMissReason::InvalidEnvelope { .. })
                && !blob_starts_with_envelope_magic(v2_store, digest)?
                && let BlobReadOutcome::Hit(bytes) = raw_store
                    .read_verified(digest)
                    .map_err(|err| err.to_string())?
            {
                *legacy_raw_seen = true;
                return Ok(bytes);
            }
            Err(format!("{label} unavailable: {reason}"))
        }
    }
}

fn check_output_blob_for_doctor(
    v2_store: &BlobStore,
    raw_store: &BlobStore,
    digest: &PayloadDigest,
    label: &str,
    legacy_raw_seen: &mut bool,
) -> Result<(), String> {
    match v2_store
        .read_verified(digest)
        .map_err(|err| err.to_string())?
    {
        BlobReadOutcome::Hit(_) => Ok(()),
        BlobReadOutcome::Miss(reason) => {
            if matches!(reason, BlobMissReason::InvalidEnvelope { .. })
                && !blob_starts_with_envelope_magic(v2_store, digest)?
                && matches!(
                    raw_store
                        .verify_blob(digest)
                        .map_err(|err| err.to_string())?,
                    BlobVerifyOutcome::Valid
                )
            {
                *legacy_raw_seen = true;
                return Ok(());
            }
            Err(format!("{label} unavailable: {reason}"))
        }
    }
}

fn blob_starts_with_envelope_magic(
    store: &BlobStore,
    digest: &PayloadDigest,
) -> Result<bool, String> {
    let path = store
        .blob_path(&digest.sha256)
        .map_err(|err| err.to_string())?;
    let meta = match fs::symlink_metadata(&path) {
        Ok(meta) => meta,
        // Fail closed so callers keep the original v2 miss reason when the entry disappears.
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(true),
        Err(err) => return Err(format!("cannot stat blob `{}`: {err}", path.display())),
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Ok(true);
    }
    let mut file =
        File::open(&path).map_err(|err| format!("cannot open blob `{}`: {err}", path.display()))?;
    let mut prefix = [0u8; ENVELOPE_MAGIC.len()];
    let mut filled = 0usize;
    while filled < prefix.len() {
        let read = file
            .read(&mut prefix[filled..])
            .map_err(|err| format!("cannot read blob `{}`: {err}", path.display()))?;
        if read == 0 {
            return Ok(false);
        }
        filled += read;
    }
    Ok(prefix == ENVELOPE_MAGIC)
}

/// Look up and fully verify a cached [`EmittedOutputRecord`] and every referenced blob.
///
/// Returns `Ok(None)` when no entry exists for `key`, and `Err(reason)` on any integrity,
/// safety, schema, or blob-verification failure. Callers must treat both as fail-closed misses.
pub(super) fn try_load_verified_output(
    cache_root: &Path,
    key: &EmittedOutputKey,
) -> Result<Option<VerifiedEmittedOutput>, String> {
    key.verify_integrity()?;
    let outputs_root = outputs_store_root(cache_root);
    let canonical_root = match fs::canonicalize(&outputs_root) {
        Ok(root) => root,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(format!("canonicalize outputs store: {err}")),
    };
    let index_dir = outputs_root.join(OUTPUT_INDEX_DIR_NAME);
    let expected_index_dir = canonical_root.join(OUTPUT_INDEX_DIR_NAME);
    if !check_contained_dir_exists(&index_dir, &canonical_root, &expected_index_dir)? {
        return Ok(None);
    }
    let filename = index_file_name(&key.digest);
    let index_path = index_dir.join(&filename);
    let expected_index_path = expected_index_dir.join(&filename);
    let Some(index_bytes) =
        read_contained_regular_file(&index_path, &canonical_root, &expected_index_path)?
    else {
        return Ok(None);
    };
    let pointer: OutputIndexPointer = serde_json::from_slice(&index_bytes)
        .map_err(|err| format!("invalid emitted output index JSON: {err}"))?;
    pointer.validate(&key.digest)?;

    let blob_store = BlobStore::new_v2(&outputs_root);
    let record_bytes = match blob_store
        .read_verified(&pointer.record_blob_digest)
        .map_err(|err| err.to_string())?
    {
        BlobReadOutcome::Hit(bytes) => bytes,
        BlobReadOutcome::Miss(reason) => {
            return Err(format!("emitted output record blob unavailable: {reason}"));
        }
    };
    let record: EmittedOutputRecord = serde_json::from_slice(&record_bytes)
        .map_err(|err| format!("invalid emitted output record JSON: {err}"))?;
    record.verify_integrity(key)?;

    let mut verified_files = Vec::with_capacity(record.files.len());
    let mut source_blob_paths = Vec::with_capacity(record.files.len());
    for file_record in &record.files {
        let bytes = match blob_store
            .read_verified(&file_record.digest)
            .map_err(|err| err.to_string())?
        {
            BlobReadOutcome::Hit(bytes) => bytes,
            BlobReadOutcome::Miss(reason) => {
                return Err(format!(
                    "emitted output blob for `{}` unavailable: {reason}",
                    file_record.rel_path
                ));
            }
        };
        let blob_path = blob_store
            .blob_path(&file_record.digest.sha256)
            .map_err(|err| err.to_string())?;
        verified_files.push((file_record.clone(), bytes));
        source_blob_paths.push(blob_path);
    }

    let bundle_stdout = match &record.bundle_stdout {
        Some(digest) => match blob_store
            .read_verified(digest)
            .map_err(|err| err.to_string())?
        {
            BlobReadOutcome::Hit(bytes) => Some(bytes),
            BlobReadOutcome::Miss(reason) => {
                return Err(format!(
                    "emitted output bundle_stdout blob unavailable: {reason}"
                ));
            }
        },
        None => None,
    };
    let diagnostic_replay_stderr = match &record.diagnostic_replay_stderr {
        Some(digest) => match blob_store
            .read_verified(digest)
            .map_err(|err| err.to_string())?
        {
            BlobReadOutcome::Hit(bytes) => Some(bytes),
            BlobReadOutcome::Miss(reason) => {
                return Err(format!(
                    "emitted output diagnostic_replay_stderr blob unavailable: {reason}"
                ));
            }
        },
        None => None,
    };

    Ok(Some(VerifiedEmittedOutput {
        record,
        files: verified_files,
        source_blob_paths,
        bundle_stdout,
        diagnostic_replay_stderr,
    }))
}

/// Publish emitted output bytes and their [`EmittedOutputRecord`] atomically as immutable blobs.
///
/// Respects the [`StorageBudget::default`] ceiling fail-open and writes the index pointer last.
pub(super) fn publish_emitted_output(
    cache_root: &Path,
    key: &EmittedOutputKey,
    files: &[OutputFileInput<'_>],
    bundle_stdout: Option<&[u8]>,
    primary_rel_path: Option<&str>,
) -> Result<EmittedOutputRecord, String> {
    publish_emitted_output_with_warning_replay(
        cache_root,
        key,
        files,
        bundle_stdout,
        primary_rel_path,
        None,
    )
}

/// Publish emitted output bytes, optional stderr warning replay bytes, and their
/// [`EmittedOutputRecord`] atomically as immutable v2 blobs.
pub(super) fn publish_emitted_output_with_warning_replay(
    cache_root: &Path,
    key: &EmittedOutputKey,
    files: &[OutputFileInput<'_>],
    bundle_stdout: Option<&[u8]>,
    primary_rel_path: Option<&str>,
    diagnostic_replay_stderr: Option<&[u8]>,
) -> Result<EmittedOutputRecord, String> {
    key.verify_integrity()?;
    let outputs_root = outputs_store_root(cache_root);

    let blob_store = BlobStore::new_v2(&outputs_root);
    let mut prepared_files = Vec::with_capacity(files.len());
    let mut file_records = Vec::with_capacity(files.len());
    let mut incoming_bytes = 0u64;
    for file in files {
        validate_relative_output_path(file.rel_path)?;
        // Opaque emitted bytes (for example `.wasm`) use `Bfab` as the binary blob envelope tag;
        // verification always checks exact logical `byte_len` and SHA-256.
        let digest = PayloadDigest::compute(file.bytes, PayloadEncoding::Bfab);
        let prepared = encode_v2_envelope(file.bytes).map_err(|err| err.to_string())?;
        if !matches!(blob_store.has_verified(&digest), Ok(true)) {
            incoming_bytes = incoming_bytes.saturating_add(prepared.stored_len());
        }
        file_records.push(EmittedOutputFile {
            rel_path: file.rel_path.to_owned(),
            digest: digest.clone(),
            unix_mode: file.unix_mode,
        });
        prepared_files.push((digest, prepared));
    }

    let prepared_bundle = match bundle_stdout {
        Some(bytes) => {
            let digest = PayloadDigest::compute(bytes, PayloadEncoding::Text);
            let prepared = encode_v2_envelope(bytes).map_err(|err| err.to_string())?;
            if !matches!(blob_store.has_verified(&digest), Ok(true)) {
                incoming_bytes = incoming_bytes.saturating_add(prepared.stored_len());
            }
            Some((digest, prepared))
        }
        None => None,
    };

    let prepared_replay = match diagnostic_replay_stderr {
        Some(bytes) => {
            let digest = PayloadDigest::compute(bytes, PayloadEncoding::Text);
            let prepared = encode_v2_envelope(bytes).map_err(|err| err.to_string())?;
            if !matches!(blob_store.has_verified(&digest), Ok(true)) {
                incoming_bytes = incoming_bytes.saturating_add(prepared.stored_len());
            }
            Some((digest, prepared))
        }
        None => None,
    };

    let record = EmittedOutputRecord::build_with_warning_replay(
        key.clone(),
        file_records,
        prepared_bundle.as_ref().map(|(digest, _)| digest.clone()),
        primary_rel_path.map(str::to_owned),
        prepared_replay.as_ref().map(|(digest, _)| digest.clone()),
    )?;
    let record_json = serde_json::to_vec(&record)
        .map_err(|err| format!("cannot serialize emitted output record: {err}"))?;
    let record_blob_digest = PayloadDigest::compute(&record_json, PayloadEncoding::Text);
    let prepared_record = encode_v2_envelope(&record_json).map_err(|err| err.to_string())?;
    if !matches!(blob_store.has_verified(&record_blob_digest), Ok(true)) {
        incoming_bytes = incoming_bytes.saturating_add(prepared_record.stored_len());
    }

    let budget = faber_cli::package::ir_cache_control::resolve_storage_budget_from_env();
    let protected_route = protected_route_for_output(&key.options);
    let v2_store = V2Store::new(cache_root);
    let reservation = v2_store
        .reserve_budget(budget, incoming_bytes, &[protected_route])
        .map_err(|err| err.to_string())?;

    for (digest, prepared) in &prepared_files {
        blob_store
            .publish_prepared_v2(digest, prepared)
            .map_err(|err| err.to_string())?;
    }
    if let Some((digest, prepared)) = &prepared_bundle {
        blob_store
            .publish_prepared_v2(digest, prepared)
            .map_err(|err| err.to_string())?;
    }
    if let Some((digest, prepared)) = &prepared_replay {
        blob_store
            .publish_prepared_v2(digest, prepared)
            .map_err(|err| err.to_string())?;
    }
    blob_store
        .publish_prepared_v2(&record_blob_digest, &prepared_record)
        .map_err(|err| err.to_string())?;

    let pointer = OutputIndexPointer {
        schema_version: EMITTED_OUTPUT_SCHEMA_VERSION,
        output_key_digest: key.digest.clone(),
        record_blob_digest,
    };
    let pointer_json = serde_json::to_vec(&pointer)
        .map_err(|err| format!("cannot serialize emitted output index: {err}"))?;

    write_index_atomically(&outputs_root, &key.digest, &pointer_json)?;
    drop(reservation.commit_rescan());
    Ok(record)
}

/// Evict oldest-mtime unreferenced blobs and then oldest-mtime index pointers under
/// `<cache_root>/outputs` until total `outputs/` bytes are at or below `max_bytes`.
///
/// Symlinks and unexpected files are never followed or removed. Returns the remaining byte count.
#[cfg(test)]
pub(super) fn trim_outputs_to_budget(cache_root: &Path, max_bytes: u64) -> Result<u64, String> {
    let outputs_root = outputs_store_root(cache_root);
    let canonical_root = match fs::canonicalize(&outputs_root) {
        Ok(root) => root,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(0),
        Err(err) => return Err(format!("canonicalize outputs store: {err}")),
    };
    let index_dir = outputs_root.join(OUTPUT_INDEX_DIR_NAME);
    let expected_index_dir = canonical_root.join(OUTPUT_INDEX_DIR_NAME);
    let has_index = check_contained_dir_exists(&index_dir, &canonical_root, &expected_index_dir)?;
    let blobs_dir = outputs_root.join(BLOBS_DIR_NAME);
    let expected_blobs_dir = canonical_root.join(BLOBS_DIR_NAME);
    let has_blobs = check_contained_dir_exists(&blobs_dir, &canonical_root, &expected_blobs_dir)?;
    let tmp_dir = outputs_root.join(OUTPUT_TMP_DIR_NAME);
    let expected_tmp_dir = canonical_root.join(OUTPUT_TMP_DIR_NAME);
    let has_tmp = check_contained_dir_exists(&tmp_dir, &canonical_root, &expected_tmp_dir)?;

    let mut index_entries = if has_index {
        collect_output_index_entries(&index_dir, &canonical_root, &outputs_root)?
    } else {
        Vec::new()
    };
    let (mut blob_entries, shard_dirs) = if has_blobs {
        collect_output_blob_entries(&blobs_dir, &canonical_root)?
    } else {
        (Vec::new(), Vec::new())
    };
    let tmp_bytes = if has_tmp {
        measure_flat_regular_bytes(&tmp_dir, &canonical_root)?
    } else {
        0
    };

    let mut total_bytes = tmp_bytes
        .saturating_add(
            index_entries
                .iter()
                .fold(0u64, |acc, entry| acc.saturating_add(entry.byte_len)),
        )
        .saturating_add(
            blob_entries
                .iter()
                .fold(0u64, |acc, entry| acc.saturating_add(entry.byte_len)),
        );
    if total_bytes <= max_bytes {
        return Ok(total_bytes);
    }

    let mut referenced = BTreeSet::new();
    for entry in &index_entries {
        referenced.extend(entry.referenced_digests.iter().cloned());
    }

    blob_entries.sort_by(|left, right| {
        left.modified
            .cmp(&right.modified)
            .then_with(|| left.path.cmp(&right.path))
    });
    let mut kept_blobs = Vec::with_capacity(blob_entries.len());
    for blob in blob_entries {
        if total_bytes > max_bytes
            && !referenced.contains(&blob.digest_hex)
            && remove_output_regular_file(&blob.path)?
        {
            total_bytes = total_bytes.saturating_sub(blob.byte_len);
        } else {
            kept_blobs.push(blob);
        }
    }

    if total_bytes > max_bytes {
        index_entries.sort_by(|left, right| {
            left.modified
                .cmp(&right.modified)
                .then_with(|| left.path.cmp(&right.path))
        });
        let mut live_referenced = BTreeSet::new();
        let mut dropped_any = false;
        let mut idx = 0usize;
        while idx < index_entries.len() {
            let entry = &index_entries[idx];
            if total_bytes > max_bytes {
                if remove_output_regular_file(&entry.path)? {
                    total_bytes = total_bytes.saturating_sub(entry.byte_len);
                    dropped_any = true;
                }
            } else {
                live_referenced.extend(entry.referenced_digests.iter().cloned());
            }
            idx += 1;
        }
        if dropped_any {
            for blob in kept_blobs {
                if total_bytes <= max_bytes {
                    break;
                }
                if !live_referenced.contains(&blob.digest_hex)
                    && remove_output_regular_file(&blob.path)?
                {
                    total_bytes = total_bytes.saturating_sub(blob.byte_len);
                }
            }
        }
    }

    for shard in shard_dirs {
        drop(fs::remove_dir(shard));
    }
    Ok(total_bytes)
}

#[cfg(test)]
struct OutputIndexEntry {
    path: PathBuf,
    byte_len: u64,
    modified: std::time::SystemTime,
    referenced_digests: BTreeSet<String>,
}

#[cfg(test)]
struct OutputBlobEntry {
    digest_hex: String,
    path: PathBuf,
    byte_len: u64,
    modified: std::time::SystemTime,
}

#[cfg(test)]
fn collect_output_index_entries(
    index_dir: &Path,
    canonical_root: &Path,
    outputs_root: &Path,
) -> Result<Vec<OutputIndexEntry>, String> {
    let mut entries = Vec::new();
    let blob_store = BlobStore::new_v2(outputs_root);
    let read_dir =
        fs::read_dir(index_dir).map_err(|err| format!("read `{}`: {err}", index_dir.display()))?;
    for item in read_dir {
        let Ok(entry) = item else {
            continue;
        };
        let file_name = entry.file_name();
        let Some(name_str) = file_name.to_str() else {
            continue;
        };
        if !name_str
            .strip_suffix(OUTPUT_INDEX_EXTENSION)
            .is_some_and(|stem| stem.ends_with('.'))
        {
            continue;
        }
        let path = index_dir.join(&file_name);
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            continue;
        }
        let expected_path = index_dir.join(&file_name);
        let Ok(Some(raw)) = read_contained_regular_file(&path, canonical_root, &expected_path)
        else {
            continue;
        };
        let mut referenced_digests = BTreeSet::new();
        if let Ok(pointer) = serde_json::from_slice::<OutputIndexPointer>(&raw) {
            referenced_digests.insert(pointer.record_blob_digest.sha256.as_str().to_owned());
            if let Ok(BlobReadOutcome::Hit(rec_bytes)) =
                blob_store.read_verified(&pointer.record_blob_digest)
                && let Ok(record) = serde_json::from_slice::<EmittedOutputRecord>(&rec_bytes)
            {
                for file in &record.files {
                    referenced_digests.insert(file.digest.sha256.as_str().to_owned());
                }
                if let Some(bundle) = &record.bundle_stdout {
                    referenced_digests.insert(bundle.sha256.as_str().to_owned());
                }
                if let Some(replay) = &record.diagnostic_replay_stderr {
                    referenced_digests.insert(replay.sha256.as_str().to_owned());
                }
            }
        }
        entries.push(OutputIndexEntry {
            path,
            byte_len: meta.len(),
            modified: meta.modified().unwrap_or(std::time::UNIX_EPOCH),
            referenced_digests,
        });
    }
    Ok(entries)
}

#[cfg(test)]
fn collect_output_blob_entries(
    blobs_dir: &Path,
    canonical_root: &Path,
) -> Result<(Vec<OutputBlobEntry>, Vec<PathBuf>), String> {
    let mut blobs = Vec::new();
    let mut shards = Vec::new();
    let read_dir =
        fs::read_dir(blobs_dir).map_err(|err| format!("read `{}`: {err}", blobs_dir.display()))?;
    for item in read_dir {
        let Ok(shard_entry) = item else {
            continue;
        };
        let shard_name = shard_entry.file_name();
        let Some(shard_str) = shard_name.to_str() else {
            continue;
        };
        if shard_str.len() != 2
            || !shard_str
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            continue;
        }
        let shard_dir = blobs_dir.join(&shard_name);
        if !check_contained_dir_exists(&shard_dir, canonical_root, &shard_dir)? {
            continue;
        }
        shards.push(shard_dir.clone());
        let Ok(files) = fs::read_dir(&shard_dir) else {
            continue;
        };
        for file_res in files {
            let Ok(file_entry) = file_res else {
                continue;
            };
            let file_name = file_entry.file_name();
            let Some(name_str) = file_name.to_str() else {
                continue;
            };
            let Some(stem) = name_str
                .strip_suffix(BLOB_EXTENSION)
                .and_then(|s| s.strip_suffix('.'))
            else {
                continue;
            };
            let path = shard_dir.join(&file_name);
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                continue;
            }
            let Ok(canonical) = fs::canonicalize(&path) else {
                continue;
            };
            if !canonical.starts_with(canonical_root) || canonical != path {
                continue;
            }
            blobs.push(OutputBlobEntry {
                digest_hex: stem.to_owned(),
                path,
                byte_len: meta.len(),
                modified: meta.modified().unwrap_or(std::time::UNIX_EPOCH),
            });
        }
    }
    Ok((blobs, shards))
}

#[cfg(test)]
fn measure_flat_regular_bytes(dir: &Path, canonical_root: &Path) -> Result<u64, String> {
    let mut total = 0u64;
    let read_dir = fs::read_dir(dir).map_err(|err| format!("read `{}`: {err}", dir.display()))?;
    for item in read_dir {
        let Ok(entry) = item else {
            continue;
        };
        let path = dir.join(entry.file_name());
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            continue;
        }
        let Ok(canonical) = fs::canonicalize(&path) else {
            continue;
        };
        if canonical.starts_with(canonical_root) && canonical == path {
            total = total.saturating_add(meta.len());
        }
    }
    Ok(total)
}

#[cfg(test)]
fn remove_output_regular_file(path: &Path) -> Result<bool, String> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(false),
        Err(err) => return Err(format!("lstat `{}`: {err}", path.display())),
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Ok(false);
    }
    match fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(false),
        Err(err) => Err(format!("remove `{}`: {err}", path.display())),
    }
}

fn protected_route_for_output(options: &OutputTargetOptions) -> V2HeadRoute {
    if options.target == "clif" && options.route == PackageRouteKind::Build {
        return V2HeadRoute::clif_build();
    }
    match options.route {
        PackageRouteKind::Build => V2HeadRoute::wasm_build(),
        PackageRouteKind::Emit => V2HeadRoute::wasm_emit(),
        PackageRouteKind::Other => V2HeadRoute::default_route(),
    }
}

/// Atomically materialize verified build outputs into `build_dir`.
pub(super) fn materialize_build_output(
    verified: &VerifiedEmittedOutput,
    build_dir: &Path,
    target: &str,
    extension: &str,
) -> Result<PathBuf, Failure> {
    materialize_build_output_with_options(
        verified,
        build_dir,
        target,
        extension,
        super::emitter_files::PublishOptions::default(),
    )?
    .ok_or_else(|| {
        Failure::new(
            faber_cli::exit_status::CANT_CREATE,
            "cannot publish cached package: missing package entry artifact",
        )
    })
}

/// Atomically materialize verified build outputs into `build_dir` with capability-negotiated
/// bundle publication options (preserving manifest allowlists across `--with-tests` transitions).
pub(super) fn materialize_build_output_with_options(
    verified: &VerifiedEmittedOutput,
    build_dir: &Path,
    target: &str,
    extension: &str,
    publish_options: super::emitter_files::PublishOptions<'_>,
) -> Result<Option<PathBuf>, Failure> {
    if let Some(bundle_bytes) = &verified.bundle_stdout {
        return super::emitter_files::publish_bundle(
            build_dir,
            target,
            extension,
            publish_options,
            bundle_bytes,
        )
        .map_err(|error| {
            Failure::new(
                faber_cli::exit_status::CANT_CREATE,
                format!("cannot publish cached package: {error}"),
            )
        });
    }
    let primary_rel = verified
        .record
        .primary_rel_path
        .as_deref()
        .or_else(|| {
            verified
                .files
                .first()
                .map(|(meta, _)| meta.rel_path.as_str())
        })
        .ok_or_else(|| {
            Failure::new(
                faber_cli::exit_status::DATA_ERROR,
                "cached emitted output record has no primary artifact",
            )
        })?;
    for (idx, (meta, bytes)) in verified.files.iter().enumerate() {
        let dest = build_dir.join(&meta.rel_path);
        let source = verified
            .source_blob_paths
            .get(idx)
            .map(|path| (path.as_path(), &meta.digest));
        materialize_file_atomically(&dest, source, bytes, meta.unix_mode)?;
    }
    Ok(Some(build_dir.join(primary_rel)))
}

/// Materialize verified `emit` output to `output` (when provided) or `stdout`.
pub(super) fn materialize_emit_output(
    verified: &VerifiedEmittedOutput,
    output: Option<&Path>,
) -> Result<(), Failure> {
    let (meta, bytes) = verified.files.first().ok_or_else(|| {
        Failure::new(
            faber_cli::exit_status::DATA_ERROR,
            "cached emit output record has no artifact",
        )
    })?;
    if let Some(path) = output {
        let source = verified
            .source_blob_paths
            .first()
            .map(|blob_path| (blob_path.as_path(), &meta.digest));
        materialize_file_atomically(path, source, bytes, None)
    } else {
        std::io::stdout().write_all(bytes).map_err(|error| {
            Failure::new(
                faber_cli::exit_status::CANT_CREATE,
                format!("cannot write cached plugin output: {error}"),
            )
        })
    }
}

enum CowCloneStatus {
    Cloned,
    RetryName,
    Fallback,
}

/// Attempt to materialize an independent copy-on-write clone of `src_path` at `tmp_path`,
/// verifying distinct inode identity and digest integrity before returning [`CowCloneStatus::Cloned`].
///
/// Never creates hardlinks between cache blobs and mutable user outputs.
#[cfg(target_os = "macos")]
fn try_cow_clone_to_temp(
    src_path: &Path,
    tmp_path: &Path,
    expected: &PayloadDigest,
    unix_mode: Option<u32>,
) -> CowCloneStatus {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};

    const CLONE_NOFOLLOW: u32 = 0x0001;
    unsafe extern "C" {
        fn clonefile(src: *const libc::c_char, dst: *const libc::c_char, flags: u32)
        -> libc::c_int;
    }

    let Ok(src_meta) = fs::symlink_metadata(src_path) else {
        return CowCloneStatus::Fallback;
    };
    if src_meta.file_type().is_symlink()
        || !src_meta.file_type().is_file()
        || src_meta.len() != expected.byte_len
    {
        return CowCloneStatus::Fallback;
    }
    let Ok(src_c) = CString::new(src_path.as_os_str().as_bytes()) else {
        return CowCloneStatus::Fallback;
    };
    let Ok(tmp_c) = CString::new(tmp_path.as_os_str().as_bytes()) else {
        return CowCloneStatus::Fallback;
    };

    // SAFETY: Both pointers reference valid NUL-terminated `CString` buffers for the duration of
    // the call, and `CLONE_NOFOLLOW` prevents following a symlink at `src_path`.
    let rc = unsafe { clonefile(src_c.as_ptr(), tmp_c.as_ptr(), CLONE_NOFOLLOW) };
    if rc != 0 {
        let err = std::io::Error::last_os_error();
        return if err.kind() == ErrorKind::AlreadyExists {
            CowCloneStatus::RetryName
        } else {
            CowCloneStatus::Fallback
        };
    }

    let mut guard = StagingCleanup {
        path: tmp_path.to_path_buf(),
        active: true,
    };

    let Ok(mut tmp_file) = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(tmp_path)
    else {
        return CowCloneStatus::Fallback;
    };
    let Ok(tmp_meta) = tmp_file.metadata() else {
        return CowCloneStatus::Fallback;
    };
    // Refuse shared inode identity or read-only cloned blobs when default writable mode is expected.
    if !tmp_meta.file_type().is_file()
        || (tmp_meta.dev() == src_meta.dev() && tmp_meta.ino() == src_meta.ino())
        || tmp_meta.len() != expected.byte_len
        || (unix_mode.is_none() && tmp_meta.permissions().readonly())
    {
        return CowCloneStatus::Fallback;
    }
    if !verify_reader_matches_digest(&mut tmp_file, expected) {
        return CowCloneStatus::Fallback;
    }
    if let Some(mode) = unix_mode
        && tmp_file
            .set_permissions(fs::Permissions::from_mode(mode))
            .is_err()
    {
        return CowCloneStatus::Fallback;
    }
    drop(tmp_file);
    guard.active = false;
    CowCloneStatus::Cloned
}

#[cfg(target_os = "linux")]
fn try_cow_clone_to_temp(
    src_path: &Path,
    tmp_path: &Path,
    expected: &PayloadDigest,
    unix_mode: Option<u32>,
) -> CowCloneStatus {
    use std::io::{Seek, SeekFrom};
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
    use std::os::unix::io::AsRawFd;

    // `_IOW(0x94, 9, int)` from `<linux/fs.h>`.
    const FICLONE: u32 = 0x4004_9409;

    let Ok(src_file) = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(src_path)
    else {
        return CowCloneStatus::Fallback;
    };
    let Ok(src_meta) = src_file.metadata() else {
        return CowCloneStatus::Fallback;
    };
    if !src_meta.file_type().is_file() || src_meta.len() != expected.byte_len {
        return CowCloneStatus::Fallback;
    }

    let mut tmp_file = match OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(tmp_path)
    {
        Ok(file) => file,
        Err(err) if err.kind() == ErrorKind::AlreadyExists => return CowCloneStatus::RetryName,
        Err(_) => return CowCloneStatus::Fallback,
    };
    let mut guard = StagingCleanup {
        path: tmp_path.to_path_buf(),
        active: true,
    };

    // SAFETY: Both `tmp_file` and `src_file` are open regular file descriptors owned by this
    // function; `FICLONE` takes `src_fd` by value as its single argument.
    #[allow(clippy::cast_possible_wrap)]
    // WHY: musl defines `libc::Ioctl` as `c_int`, glibc as `c_ulong`.
    let rc = unsafe {
        libc::ioctl(
            tmp_file.as_raw_fd(),
            FICLONE as libc::Ioctl,
            src_file.as_raw_fd(),
        )
    };
    if rc != 0 {
        return CowCloneStatus::Fallback;
    }

    let Ok(tmp_meta) = tmp_file.metadata() else {
        return CowCloneStatus::Fallback;
    };
    if !tmp_meta.file_type().is_file()
        || (tmp_meta.dev() == src_meta.dev() && tmp_meta.ino() == src_meta.ino())
        || tmp_meta.len() != expected.byte_len
        || (unix_mode.is_none() && tmp_meta.permissions().readonly())
    {
        return CowCloneStatus::Fallback;
    }
    if tmp_file.seek(SeekFrom::Start(0)).is_err()
        || !verify_reader_matches_digest(&mut tmp_file, expected)
    {
        return CowCloneStatus::Fallback;
    }
    if let Some(mode) = unix_mode
        && tmp_file
            .set_permissions(fs::Permissions::from_mode(mode))
            .is_err()
    {
        return CowCloneStatus::Fallback;
    }
    drop(tmp_file);
    guard.active = false;
    CowCloneStatus::Cloned
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn try_cow_clone_to_temp(
    _src_path: &Path,
    _tmp_path: &Path,
    _expected: &PayloadDigest,
    _unix_mode: Option<u32>,
) -> CowCloneStatus {
    CowCloneStatus::Fallback
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn verify_reader_matches_digest(reader: &mut impl Read, expected: &PayloadDigest) -> bool {
    let mut hasher = handroll::Sha256::new();
    let mut buf = [0u8; HASH_READ_BUFFER_LEN];
    let mut total = 0u64;
    loop {
        let Ok(read) = reader.read(&mut buf) else {
            return false;
        };
        if read == 0 {
            break;
        }
        total = total.saturating_add(read as u64);
        if total > expected.byte_len {
            return false;
        }
        hasher.update(&buf[..read]);
    }
    total == expected.byte_len && hasher.finalize_hex() == expected.sha256.as_str()
}

fn materialize_file_atomically(
    dest: &Path,
    cow_source: Option<(&Path, &PayloadDigest)>,
    bytes: &[u8],
    unix_mode: Option<u32>,
) -> Result<(), Failure> {
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|error| {
        Failure::new(
            faber_cli::exit_status::CANT_CREATE,
            format!("cannot create `{}`: {error}", parent.display()),
        )
    })?;

    if let Some((src_path, expected)) = cow_source {
        let pid = std::process::id();
        for _ in 0..MAX_TEMP_CREATE_ATTEMPTS {
            let seq = INDEX_STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
            let candidate = parent.join(format!(".faber-emit-{pid}-{seq}.tmp"));
            match try_cow_clone_to_temp(src_path, &candidate, expected, unix_mode) {
                CowCloneStatus::Cloned => {
                    let mut guard = StagingCleanup {
                        path: candidate.clone(),
                        active: true,
                    };
                    fs::rename(&candidate, dest).map_err(|error| {
                        Failure::new(
                            faber_cli::exit_status::CANT_CREATE,
                            format!("cannot publish `{}`: {error}", dest.display()),
                        )
                    })?;
                    guard.active = false;
                    phase_counts::record_persisted_write();
                    return Ok(());
                }
                CowCloneStatus::RetryName => continue,
                CowCloneStatus::Fallback => break,
            }
        }
    }

    write_file_atomically(dest, bytes, unix_mode)
}

fn write_file_atomically(dest: &Path, bytes: &[u8], unix_mode: Option<u32>) -> Result<(), Failure> {
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|error| {
        Failure::new(
            faber_cli::exit_status::CANT_CREATE,
            format!("cannot create `{}`: {error}", parent.display()),
        )
    })?;
    if unix_mode.is_none() {
        // Use `OpenOptions::create_new` so the OS applies the default `0o666 & !umask` mode
        // matching cold `std::fs::write` output rather than `NamedTempFile`'s hardcoded `0o600`.
        let pid = std::process::id();
        let mut created = None;
        for _ in 0..MAX_TEMP_CREATE_ATTEMPTS {
            let seq = INDEX_STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
            let candidate = parent.join(format!(".faber-emit-{pid}-{seq}.tmp"));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(file) => {
                    created = Some((candidate, file));
                    break;
                }
                Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
                Err(error) => {
                    return Err(Failure::new(
                        faber_cli::exit_status::CANT_CREATE,
                        format!(
                            "cannot create build artifact in `{}`: {error}",
                            parent.display()
                        ),
                    ));
                }
            }
        }
        let (tmp_path, mut tmp_file) = created.ok_or_else(|| {
            Failure::new(
                faber_cli::exit_status::CANT_CREATE,
                format!(
                    "cannot allocate temporary artifact file in `{}`",
                    parent.display()
                ),
            )
        })?;
        let mut guard = StagingCleanup {
            path: tmp_path.clone(),
            active: true,
        };
        tmp_file.write_all(bytes).map_err(|error| {
            Failure::new(
                faber_cli::exit_status::CANT_CREATE,
                format!("cannot write `{}`: {error}", dest.display()),
            )
        })?;
        drop(tmp_file);
        fs::rename(&tmp_path, dest).map_err(|error| {
            Failure::new(
                faber_cli::exit_status::CANT_CREATE,
                format!("cannot publish `{}`: {error}", dest.display()),
            )
        })?;
        guard.active = false;
        phase_counts::record_persisted_write();
        return Ok(());
    }
    let mut temp = tempfile::NamedTempFile::new_in(parent).map_err(|error| {
        Failure::new(
            faber_cli::exit_status::CANT_CREATE,
            format!(
                "cannot create build artifact in `{}`: {error}",
                parent.display()
            ),
        )
    })?;
    temp.write_all(bytes).map_err(|error| {
        Failure::new(
            faber_cli::exit_status::CANT_CREATE,
            format!("cannot write `{}`: {error}", dest.display()),
        )
    })?;
    #[cfg(unix)]
    if let Some(mode) = unix_mode {
        use std::os::unix::fs::PermissionsExt;
        temp.as_file()
            .set_permissions(fs::Permissions::from_mode(mode))
            .map_err(|error| {
                Failure::new(
                    faber_cli::exit_status::CANT_CREATE,
                    format!("cannot set permissions on `{}`: {error}", dest.display()),
                )
            })?;
    }
    #[cfg(not(unix))]
    let _mode = unix_mode;
    temp.persist(dest).map_err(|error| {
        Failure::new(
            faber_cli::exit_status::CANT_CREATE,
            format!("cannot publish `{}`: {error}", dest.display()),
        )
    })?;
    phase_counts::record_persisted_write();
    Ok(())
}

fn index_file_name(digest: &Sha256Hex) -> String {
    format!("{}.{OUTPUT_INDEX_EXTENSION}", digest.as_str())
}

fn validate_relative_output_path(path: &str) -> Result<(), String> {
    if path.is_empty() {
        return Err("emitted output path must not be empty".to_owned());
    }
    if path.contains('\0') || path.chars().any(char::is_control) {
        return Err(format!(
            "emitted output path `{path}` contains control characters"
        ));
    }
    if path.contains('\\') || path.contains(':') || path.starts_with('/') || path.ends_with('/') {
        return Err(format!("emitted output path `{path}` is not safe relative"));
    }
    for segment in path.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(format!(
                "emitted output path `{path}` contains invalid segment `{segment}`"
            ));
        }
        let mut components = Path::new(segment).components();
        if !matches!(
            (components.next(), components.next()),
            (Some(Component::Normal(_)), None)
        ) {
            return Err(format!(
                "emitted output path `{path}` contains non-normal segment `{segment}`"
            ));
        }
    }
    Ok(())
}

fn check_contained_dir_exists(
    dir: &Path,
    canonical_root: &Path,
    expected_canonical: &Path,
) -> Result<bool, String> {
    let meta = match fs::symlink_metadata(dir) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(false),
        Err(err) => return Err(format!("lstat `{}`: {err}", dir.display())),
    };
    if meta.file_type().is_symlink() {
        return Err(format!("refusing symlink directory `{}`", dir.display()));
    }
    if !meta.file_type().is_dir() {
        return Err(format!("expected directory at `{}`", dir.display()));
    }
    let canonical = match fs::canonicalize(dir) {
        Ok(path) => path,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(false),
        Err(err) => return Err(format!("canonicalize `{}`: {err}", dir.display())),
    };
    if !canonical.starts_with(canonical_root) || canonical != expected_canonical {
        return Err(format!(
            "directory `{}` escaped outputs store root",
            dir.display()
        ));
    }
    Ok(true)
}

fn ensure_contained_dir(
    root: &Path,
    canonical_root: &Path,
    component: &str,
) -> Result<PathBuf, String> {
    let dir = root.join(component);
    let expected = canonical_root.join(component);
    if !check_contained_dir_exists(&dir, canonical_root, &expected)? {
        match fs::create_dir(&dir) {
            Ok(()) => {}
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {}
            Err(err) => return Err(format!("create directory `{}`: {err}", dir.display())),
        }
        if !check_contained_dir_exists(&dir, canonical_root, &expected)? {
            return Err(format!(
                "directory `{}` missing after creation",
                dir.display()
            ));
        }
    }
    Ok(dir)
}

fn read_contained_regular_file(
    path: &Path,
    canonical_root: &Path,
    expected_canonical: &Path,
) -> Result<Option<Vec<u8>>, String> {
    let link_meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(format!("lstat `{}`: {err}", path.display())),
    };
    if link_meta.file_type().is_symlink() {
        return Err(format!("refusing symlink file `{}`", path.display()));
    }
    if !link_meta.file_type().is_file() {
        return Err(format!("expected regular file at `{}`", path.display()));
    }
    let canonical = match fs::canonicalize(path) {
        Ok(canonical) => canonical,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(format!("canonicalize `{}`: {err}", path.display())),
    };
    if !canonical.starts_with(canonical_root) || canonical != expected_canonical {
        return Err(format!(
            "file `{}` escaped outputs store root",
            path.display()
        ));
    }
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW);
    }
    let file = match options.open(path) {
        Ok(file) => file,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(format!("open `{}`: {err}", path.display())),
    };
    let open_meta = file
        .metadata()
        .map_err(|err| format!("stat open `{}`: {err}", path.display()))?;
    if !open_meta.file_type().is_file() {
        return Err(format!("opened entry `{}` is not a file", path.display()));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if open_meta.dev() != link_meta.dev() || open_meta.ino() != link_meta.ino() {
            return Err(format!(
                "file `{}` changed identity during read",
                path.display()
            ));
        }
    }
    if open_meta.len() > MAX_INDEX_BYTES {
        return Err(format!(
            "emitted output index `{}` exceeds maximum size ({} > {MAX_INDEX_BYTES})",
            path.display(),
            open_meta.len()
        ));
    }
    let mut bytes = Vec::new();
    file.take(MAX_INDEX_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|err| format!("read `{}`: {err}", path.display()))?;
    if bytes.len() as u64 > MAX_INDEX_BYTES {
        return Err(format!(
            "emitted output index `{}` exceeded maximum size during read",
            path.display()
        ));
    }
    Ok(Some(bytes))
}

struct StagingCleanup {
    path: PathBuf,
    active: bool,
}

impl Drop for StagingCleanup {
    fn drop(&mut self) {
        if self.active {
            drop(fs::remove_file(&self.path));
        }
    }
}

fn write_index_atomically(
    outputs_root: &Path,
    key_digest: &Sha256Hex,
    bytes: &[u8],
) -> Result<(), String> {
    let canonical_root = fs::canonicalize(outputs_root)
        .map_err(|err| format!("canonicalize outputs store: {err}"))?;
    let index_dir = ensure_contained_dir(outputs_root, &canonical_root, OUTPUT_INDEX_DIR_NAME)?;
    let tmp_dir = ensure_contained_dir(outputs_root, &canonical_root, OUTPUT_TMP_DIR_NAME)?;
    let final_path = index_dir.join(index_file_name(key_digest));

    if let Ok(meta) = fs::symlink_metadata(&final_path)
        && meta.file_type().is_symlink()
    {
        return Err(format!(
            "refusing to overwrite symlink index `{}`",
            final_path.display()
        ));
    }

    let pid = std::process::id();
    let prefix = &key_digest.as_str()[..12.min(key_digest.as_str().len())];
    let mut created = None;
    for _ in 0..MAX_TEMP_CREATE_ATTEMPTS {
        let seq = INDEX_STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = tmp_dir.join(format!("output-index-{prefix}-{pid}-{seq}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                created = Some((candidate, file));
                break;
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(format!(
                    "create staging index `{}`: {err}",
                    candidate.display()
                ));
            }
        }
    }
    let (tmp_path, mut tmp_file) =
        created.ok_or_else(|| "failed to allocate staging index filename".to_owned())?;
    let mut guard = StagingCleanup {
        path: tmp_path.clone(),
        active: true,
    };
    tmp_file
        .write_all(bytes)
        .map_err(|err| format!("write staging index: {err}"))?;
    tmp_file
        .flush()
        .map_err(|err| format!("flush staging index: {err}"))?;
    drop(tmp_file);

    ensure_contained_dir(outputs_root, &canonical_root, OUTPUT_INDEX_DIR_NAME)?;
    fs::rename(&tmp_path, &final_path).map_err(|err| format!("publish output index: {err}"))?;
    guard.active = false;
    Ok(())
}

pub(super) fn hash_len_prefixed_str(hasher: &mut handroll::Sha256, value: &str) {
    hasher.update(&(value.len() as u64).to_be_bytes());
    hasher.update(value.as_bytes());
}

fn hash_payload_digest(hasher: &mut handroll::Sha256, digest: &PayloadDigest) {
    hash_len_prefixed_str(hasher, digest.sha256.as_str());
    hasher.update(&digest.byte_len.to_be_bytes());
    hash_len_prefixed_str(hasher, digest.encoding.as_str());
}

pub(super) fn compute_output_key_digest(
    schema_version: u32,
    exact_key_digest: &Sha256Hex,
    emitter_sha256: &Sha256Hex,
    options: &OutputTargetOptions,
) -> Result<Sha256Hex, String> {
    let mut hasher = handroll::Sha256::new();
    hasher.update(OUTPUT_KEY_DOMAIN_V1);
    hasher.update(&schema_version.to_be_bytes());
    hash_len_prefixed_str(&mut hasher, exact_key_digest.as_str());
    hash_len_prefixed_str(&mut hasher, emitter_sha256.as_str());
    options.hash_into(&mut hasher);
    Sha256Hex::parse("emitted_output.key.digest", hasher.finalize_hex())
        .map_err(|err| err.to_string())
}

fn compute_output_record_digest(
    schema_version: u32,
    key: &EmittedOutputKey,
    files: &[EmittedOutputFile],
    bundle_stdout: Option<&PayloadDigest>,
    primary_rel_path: Option<&str>,
    diagnostic_replay_stderr: Option<&PayloadDigest>,
) -> Result<Sha256Hex, String> {
    let mut hasher = handroll::Sha256::new();
    hasher.update(OUTPUT_RECORD_DOMAIN_V1);
    hasher.update(&schema_version.to_be_bytes());
    hash_len_prefixed_str(&mut hasher, key.digest.as_str());
    hasher.update(&(files.len() as u64).to_be_bytes());
    for file in files {
        file.hash_into(&mut hasher);
    }
    match bundle_stdout {
        Some(bundle) => {
            hasher.update(&[1]);
            hash_payload_digest(&mut hasher, bundle);
        }
        None => hasher.update(&[0]),
    }
    match primary_rel_path {
        Some(primary) => {
            hasher.update(&[1]);
            hash_len_prefixed_str(&mut hasher, primary);
        }
        None => hasher.update(&[0]),
    }
    // Preserve legacy digest stability when `diagnostic_replay_stderr` is absent.
    if let Some(replay) = diagnostic_replay_stderr {
        hasher.update(&[2]);
        hash_payload_digest(&mut hasher, replay);
    }
    Sha256Hex::parse("emitted_output.record_digest", hasher.finalize_hex())
        .map_err(|err| err.to_string())
}
