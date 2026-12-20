//! Safe, immutable content-addressed blob storage for the v1 IR cache store.
//!
//! Blobs live under `<root>/blobs/<2-char-shard>/<sha256>.blob`, staged through a sibling
//! `<root>/tmp/` directory on the same filesystem. Every path derived from a digest is strictly
//! validated before joining, every cache-owned directory and file component is checked against
//! symlinks and canonical containment escapes, and reads never return unverified bytes.
//!
//! Publication writes to a uniquely named temporary file with `create_new(true)`, flushes
//! (and syncs when [`BlobDurability::Durable`] is selected), verifies length and SHA-256 by
//! reading back from the open descriptor, and publishes atomically via `hard_link` (keeping
//! existing verified winners intact) or `rename` (replacing corrupt entries or when hard links
//! are unavailable). Any failure before publication removes the temporary staging file.
//!
//! Integrity digests protect against accidental corruption, truncation, and partial writes in a
//! local checkout; they do not authenticate against an adversary who can already write to the
//! checkout or cache directory.
//!
//! Generation manifest commits and garbage collection live outside this module.

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use super::blob_envelope::{
    BlobEnvelopeError, BlobEnvelopeLimits, BlobStorageFormat, PreparedV2Blob, decode_v2_to_vec,
    encode_v2_envelope, stream_decode_v2_reader,
};
use super::{PayloadDigest, PayloadEncoding, Sha256Hex, StoreContractError};

/// Directory inside the cache root holding sharded immutable blob files.
pub const BLOBS_DIR_NAME: &str = "blobs";

/// Directory inside the cache root used for same-filesystem atomic staging.
pub const TMP_DIR_NAME: &str = "tmp";

/// Filename extension appended to content-addressed blob files.
pub const BLOB_EXTENSION: &str = "blob";

const SHARD_PREFIX_LEN: usize = 2;
const TEMP_DIGEST_PREFIX_LEN: usize = 12;
const HASH_READ_BUFFER_LEN: usize = 16 * 1024;
const MAX_TEMP_CREATE_ATTEMPTS: usize = 1024;
const MAX_READ_PREALLOC: usize = 16 * 1024 * 1024;

static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

/// Errors returned by [`BlobStore`] operations that cannot proceed or complete safely.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlobStoreError {
    /// A digest failed strict 64-character lowercase hexadecimal validation before path formation.
    InvalidDigest(StoreContractError),
    /// Supplied or staged payload bytes did not match [`PayloadDigest::byte_len`].
    LengthMismatch {
        /// Expected byte length from [`PayloadDigest`].
        expected: u64,
        /// Observed byte length.
        actual: u64,
    },
    /// Supplied or staged payload bytes did not match [`PayloadDigest::sha256`].
    DigestMismatch {
        /// Expected SHA-256 hex digest from [`PayloadDigest`].
        expected: Sha256Hex,
        /// Computed SHA-256 hex digest.
        actual: Sha256Hex,
    },
    /// A symlink, non-regular file, non-directory container, or containment escape was encountered.
    UnsafePath {
        /// Offending filesystem path.
        path: PathBuf,
        /// Explanation of why the path was refused.
        detail: String,
    },
    /// Failed to allocate a unique staging filename inside `<root>/tmp/`.
    TempFileAllocationFailed {
        /// Staging directory where allocation failed.
        dir: PathBuf,
    },
    /// Failed to encode or verify a v2 blob storage envelope.
    Envelope(BlobEnvelopeError),
    /// Underlying filesystem I/O failure.
    Io {
        /// Path associated with the failed operation.
        path: PathBuf,
        /// Short operation label.
        operation: &'static str,
        /// OS error description.
        detail: String,
    },
}

impl BlobStoreError {
    fn io(path: impl Into<PathBuf>, operation: &'static str, error: &io::Error) -> Self {
        Self::Io {
            path: path.into(),
            operation,
            detail: error.to_string(),
        }
    }
}

impl fmt::Display for BlobStoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDigest(error) => write!(f, "invalid blob digest: {error}"),
            Self::LengthMismatch { expected, actual } => write!(
                f,
                "blob length mismatch: expected {expected} bytes, found {actual} bytes"
            ),
            Self::DigestMismatch { expected, actual } => write!(
                f,
                "blob SHA-256 mismatch: expected `{expected}`, found `{actual}`"
            ),
            Self::UnsafePath { path, detail } => {
                write!(f, "unsafe blob store path `{}`: {detail}", path.display())
            }
            Self::TempFileAllocationFailed { dir } => write!(
                f,
                "failed to allocate unique staging file in `{}`",
                dir.display()
            ),
            Self::Envelope(error) => write!(f, "blob envelope error: {error}"),
            Self::Io {
                path,
                operation,
                detail,
            } => write!(
                f,
                "blob store I/O failure during {operation} on `{}`: {detail}",
                path.display()
            ),
        }
    }
}

impl std::error::Error for BlobStoreError {}

/// Reason a verified blob lookup or integrity check did not accept an entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlobMissReason {
    /// Store root, shard directory, or blob file does not exist.
    Missing,
    /// A cache-owned directory or blob entry is a symlink (live or dangling).
    SymlinkEscape {
        /// Path of the symlink entry.
        path: PathBuf,
    },
    /// A canonicalized cache path did not match its expected contained location.
    ContainmentEscape {
        /// Path that failed canonical containment verification.
        path: PathBuf,
    },
    /// A blob entry was not a regular file, or a container entry was not a directory.
    NotRegularFile {
        /// Path with an unexpected file type.
        path: PathBuf,
    },
    /// A blob entry changed identity between inspection and open.
    ModifiedDuringRead {
        /// Path whose file identity changed during verification.
        path: PathBuf,
    },
    /// Stored byte length differed from [`PayloadDigest::byte_len`] (truncated or oversized).
    LengthMismatch {
        /// Expected byte length.
        expected: u64,
        /// Observed byte length.
        actual: u64,
    },
    /// Stored SHA-256 digest differed from [`PayloadDigest::sha256`].
    DigestMismatch {
        /// Expected SHA-256 hex digest.
        expected: Sha256Hex,
        /// Computed SHA-256 hex digest.
        actual: Sha256Hex,
    },
    /// Stored v2 blob envelope failed header, bounds, framing, or codec validation.
    InvalidEnvelope {
        /// Explanation of why the envelope was rejected.
        detail: String,
    },
}

impl fmt::Display for BlobMissReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing => f.write_str("blob entry is missing"),
            Self::SymlinkEscape { path } => {
                write!(f, "blob store refused symlink at `{}`", path.display())
            }
            Self::ContainmentEscape { path } => write!(
                f,
                "blob store path `{}` escaped canonical store root",
                path.display()
            ),
            Self::NotRegularFile { path } => write!(
                f,
                "blob store entry `{}` has an unexpected file type",
                path.display()
            ),
            Self::ModifiedDuringRead { path } => write!(
                f,
                "blob store entry `{}` changed identity during verification",
                path.display()
            ),
            Self::LengthMismatch { expected, actual } => write!(
                f,
                "blob length mismatch: expected {expected} bytes, found {actual} bytes"
            ),
            Self::DigestMismatch { expected, actual } => write!(
                f,
                "blob SHA-256 mismatch: expected `{expected}`, found `{actual}`"
            ),
            Self::InvalidEnvelope { detail } => {
                write!(f, "invalid v2 blob envelope: {detail}")
            }
        }
    }
}

/// Outcome of reading a blob with full length, SHA-256, and path-safety verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlobReadOutcome {
    /// Entry passed path-safety, length, and SHA-256 verification.
    Hit(Vec<u8>),
    /// Entry was absent, unsafe, truncated, or corrupted; no bytes are returned.
    Miss(BlobMissReason),
}

impl BlobReadOutcome {
    /// Return the verified bytes on [`Self::Hit`], or `None` on [`Self::Miss`].
    pub fn into_option(self) -> Option<Vec<u8>> {
        match self {
            Self::Hit(bytes) => Some(bytes),
            Self::Miss(_) => None,
        }
    }

    /// Return `true` if the blob passed verification and bytes were returned.
    pub const fn is_hit(&self) -> bool {
        matches!(self, Self::Hit(_))
    }

    /// Return the rejection reason when this lookup missed.
    pub const fn miss_reason(&self) -> Option<&BlobMissReason> {
        match self {
            Self::Hit(_) => None,
            Self::Miss(reason) => Some(reason),
        }
    }
}

/// Outcome of verifying a blob without retaining its bytes in memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlobVerifyOutcome {
    /// Entry exists, is safely contained, and matches length and SHA-256.
    Valid,
    /// Entry was absent, unsafe, truncated, or corrupted.
    Miss(BlobMissReason),
}

impl BlobVerifyOutcome {
    /// Return `true` if the blob passed verification.
    pub const fn is_valid(&self) -> bool {
        matches!(self, Self::Valid)
    }

    /// Return the rejection reason when verification did not accept the blob.
    pub const fn miss_reason(&self) -> Option<&BlobMissReason> {
        match self {
            Self::Valid => None,
            Self::Miss(reason) => Some(reason),
        }
    }
}

/// Outcome of publishing an immutable blob into a [`BlobStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlobPublishOutcome {
    /// Newly staged, verified, and atomically published into `blobs/`.
    Published {
        /// Final blob path inside the store.
        path: PathBuf,
    },
    /// An identical, verified entry was already present; publication was idempotent.
    AlreadyPresent {
        /// Existing verified blob path inside the store.
        path: PathBuf,
    },
    /// An existing corrupt or truncated regular file was atomically replaced via `rename`.
    ReplacedCorrupt {
        /// Final blob path inside the store.
        path: PathBuf,
        /// Verification failure observed on the previous entry.
        reason: BlobMissReason,
    },
}

impl BlobPublishOutcome {
    /// Final blob path inside the store.
    pub fn path(&self) -> &Path {
        match self {
            Self::Published { path }
            | Self::AlreadyPresent { path }
            | Self::ReplacedCorrupt { path, .. } => path,
        }
    }
}

/// Persistence durability policy for [`BlobStore`] staging and publication.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlobDurability {
    /// Flush and `sync_all` staged files and parent shard directories (legacy v1 default).
    #[default]
    Durable,
    /// Skip `sync_all` / `sync_data` calls on disposable cache writes while preserving
    /// write -> flush -> descriptor verification -> atomic `hard_link`/`rename` ordering.
    DisposableCache,
}

/// Local immutable content-addressed blob store rooted under a cache-owned directory.
#[derive(Debug, Clone)]
pub struct BlobStore {
    root: PathBuf,
    format: BlobStorageFormat,
    durability: BlobDurability,
}

impl BlobStore {
    /// Construct a handle for a legacy v1 (uncompressed) blob store rooted at `root` with
    /// [`BlobDurability::Durable`].
    ///
    /// No directories are created until [`Self::publish`] or [`Self::publish_bytes`] is called.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self::with_format_and_durability(root, BlobStorageFormat::RawV1, BlobDurability::Durable)
    }

    /// Construct a handle for a v2 (versioned envelope + Zstd-1 / raw fallback) blob store rooted
    /// at `root` with [`BlobDurability::DisposableCache`] (zero `sync_all` / `sync_data`).
    ///
    /// No directories are created until [`Self::publish`] or [`Self::publish_bytes`] is called.
    pub fn new_v2(root: impl Into<PathBuf>) -> Self {
        Self::with_format_and_durability(
            root,
            BlobStorageFormat::EnvelopeV2,
            BlobDurability::DisposableCache,
        )
    }

    /// Construct a handle for a legacy v1 blob store rooted at `root` with an explicit
    /// [`BlobDurability`].
    ///
    /// No directories are created until [`Self::publish`] or [`Self::publish_bytes`] is called.
    pub fn with_durability(root: impl Into<PathBuf>, durability: BlobDurability) -> Self {
        Self::with_format_and_durability(root, BlobStorageFormat::RawV1, durability)
    }

    /// Construct a handle for a blob store rooted at `root` with explicit [`BlobStorageFormat`]
    /// and [`BlobDurability`].
    ///
    /// No directories are created until [`Self::publish`] or [`Self::publish_bytes`] is called.
    pub fn with_format_and_durability(
        root: impl Into<PathBuf>,
        format: BlobStorageFormat,
        durability: BlobDurability,
    ) -> Self {
        Self {
            root: root.into(),
            format,
            durability,
        }
    }

    /// Return the on-disk blob storage format configured for this handle.
    pub const fn format(&self) -> BlobStorageFormat {
        self.format
    }

    /// Return the configured [`BlobDurability`] mode for this store handle.
    pub const fn durability(&self) -> BlobDurability {
        self.durability
    }

    /// Return the configured cache root directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Return the `<root>/blobs` directory path.
    pub fn blobs_dir(&self) -> PathBuf {
        self.root.join(BLOBS_DIR_NAME)
    }

    /// Return the `<root>/tmp` staging directory path (same filesystem as [`Self::blobs_dir`]).
    pub fn tmp_dir(&self) -> PathBuf {
        self.root.join(TMP_DIR_NAME)
    }

    /// Compute the expected blob path `<root>/blobs/<2-char-shard>/<sha256>.blob`.
    ///
    /// # Errors
    ///
    /// Returns [`BlobStoreError::InvalidDigest`] if `digest` is not 64 lowercase hex characters.
    pub fn blob_path(&self, digest: &Sha256Hex) -> Result<PathBuf, BlobStoreError> {
        digest
            .validate("blob.sha256")
            .map_err(BlobStoreError::InvalidDigest)?;
        Ok(validated_blob_path(&self.root, digest))
    }

    /// Compute `bytes`'s [`PayloadDigest`] under `encoding` and publish it atomically.
    ///
    /// # Errors
    ///
    /// Returns [`BlobStoreError`] if layout safety checks, staging, verification, or publication
    /// fail.
    pub fn publish_bytes(
        &self,
        bytes: &[u8],
        encoding: PayloadEncoding,
    ) -> Result<(PayloadDigest, BlobPublishOutcome), BlobStoreError> {
        let digest = PayloadDigest::compute(bytes, encoding);
        let outcome = self.publish(&digest, bytes)?;
        Ok((digest, outcome))
    }

    /// Verify `bytes` against `expected` and atomically publish them into the store.
    ///
    /// Staging uses a uniquely named file created with `create_new(true)` inside `<root>/tmp/`
    /// on the same filesystem, flushes and syncs to disk, reads back through the open descriptor
    /// to verify length and SHA-256, and publishes atomically. Any error before publication
    /// removes the staging file.
    ///
    /// An existing verified entry is treated as idempotent success ([`BlobPublishOutcome::AlreadyPresent`]).
    /// An existing corrupt or truncated regular file is atomically replaced via `rename`
    /// ([`BlobPublishOutcome::ReplacedCorrupt`]). Symlinks and non-regular files are refused
    /// without following or overwriting them.
    ///
    /// # Errors
    ///
    /// Returns [`BlobStoreError`] on invalid digests, mismatched bytes, unsafe paths, temp
    /// allocation failure, or filesystem I/O errors.
    pub fn publish(
        &self,
        expected: &PayloadDigest,
        bytes: &[u8],
    ) -> Result<BlobPublishOutcome, BlobStoreError> {
        expected
            .validate("blob.payload_digest.sha256")
            .map_err(BlobStoreError::InvalidDigest)?;
        verify_slice_matches(expected, bytes)?;

        let prepared = match self.format {
            BlobStorageFormat::RawV1 => None,
            BlobStorageFormat::EnvelopeV2 => {
                Some(encode_v2_envelope(bytes).map_err(BlobStoreError::Envelope)?)
            }
        };
        let on_disk_bytes = prepared.as_ref().map_or(bytes, |p| p.bytes.as_slice());
        self.publish_encoded_inner(expected, on_disk_bytes)
    }

    /// Publish a pre-encoded v2 envelope previously built with [`super::encode_v2_envelope`]
    /// without compressing the payload a second time.
    ///
    /// Callers must pass the logical [`PayloadDigest`] computed over the canonical uncompressed
    /// bytes. The staged file is read back and strictly decoded + hashed before publication.
    ///
    /// # Errors
    ///
    /// Returns [`BlobStoreError`] on invalid digests, mismatched envelope payloads, unsafe paths,
    /// temp allocation failure, or filesystem I/O errors.
    pub fn publish_prepared_v2(
        &self,
        expected: &PayloadDigest,
        prepared: &PreparedV2Blob,
    ) -> Result<BlobPublishOutcome, BlobStoreError> {
        if self.format != BlobStorageFormat::EnvelopeV2 {
            return Err(BlobStoreError::Envelope(BlobEnvelopeError::CodecFailure {
                operation: "compress",
                detail: "cannot publish v2 envelope into a v1 raw BlobStore".to_owned(),
            }));
        }
        expected
            .validate("blob.payload_digest.sha256")
            .map_err(BlobStoreError::InvalidDigest)?;
        self.publish_encoded_inner(expected, &prepared.bytes)
    }

    fn publish_encoded_inner(
        &self,
        expected: &PayloadDigest,
        on_disk_bytes: &[u8],
    ) -> Result<BlobPublishOutcome, BlobStoreError> {
        let canonical_root = self.ensure_root_dir()?;
        let shard = shard_prefix(&expected.sha256);
        let blob_filename = blob_file_name(&expected.sha256);
        let shard_dir = ensure_safe_dir(&self.root, &canonical_root, &[BLOBS_DIR_NAME, shard])?;
        let tmp_dir = ensure_safe_dir(&self.root, &canonical_root, &[TMP_DIR_NAME])?;
        let blob_path = shard_dir.join(&blob_filename);
        let expected_canonical = canonical_root
            .join(BLOBS_DIR_NAME)
            .join(shard)
            .join(&blob_filename);

        if let Some(existing) = check_existing_for_publish(
            &blob_path,
            &canonical_root,
            &expected_canonical,
            expected,
            self.format,
        )? {
            return Ok(existing);
        }

        let (tmp_path, mut tmp_file) = create_staging_file(&tmp_dir, &expected.sha256)?;
        let mut guard = StagingGuard::new(tmp_path.clone());

        tmp_file
            .write_all(on_disk_bytes)
            .map_err(|error| BlobStoreError::io(&tmp_path, "write staging blob", &error))?;
        tmp_file
            .flush()
            .map_err(|error| BlobStoreError::io(&tmp_path, "flush staging blob", &error))?;
        if self.durability == BlobDurability::Durable {
            tmp_file
                .sync_all()
                .map_err(|error| BlobStoreError::io(&tmp_path, "sync staging blob", &error))?;
        }
        verify_staged_descriptor(&mut tmp_file, &tmp_path, expected, self.format)?;
        drop(tmp_file);

        // Re-check container directories immediately before publishing.
        let shard_dir = ensure_safe_dir(&self.root, &canonical_root, &[BLOBS_DIR_NAME, shard])?;

        match fs::hard_link(&tmp_path, &blob_path) {
            Ok(()) => {
                // Destination is now linked; drop guard removes only the staging alias.
                if self.durability == BlobDurability::Durable {
                    sync_dir_best_effort(&shard_dir);
                }
                Ok(BlobPublishOutcome::Published { path: blob_path })
            }
            // Handles both `AlreadyExists` races and filesystems without hard-link support.
            Err(_) => resolve_existing_winner(
                &tmp_path,
                &blob_path,
                &shard_dir,
                &canonical_root,
                &expected_canonical,
                expected,
                self.format,
                self.durability,
                &mut guard,
            ),
        }
    }

    /// Read a blob only after verifying path safety, canonical containment, length, and SHA-256.
    ///
    /// Missing, symlinked, non-regular, truncated, oversized, and digest-mismatched entries are
    /// reported as [`BlobReadOutcome::Miss`] with a descriptive [`BlobMissReason`]. Unverified
    /// bytes are never returned.
    ///
    /// # Errors
    ///
    /// Returns [`BlobStoreError::InvalidDigest`] if `expected` fails format validation, or
    /// [`BlobStoreError::Io`] for unexpected filesystem I/O failures other than `NotFound`.
    pub fn read_verified(
        &self,
        expected: &PayloadDigest,
    ) -> Result<BlobReadOutcome, BlobStoreError> {
        expected
            .validate("blob.payload_digest.sha256")
            .map_err(BlobStoreError::InvalidDigest)?;
        let (blob_path, link_meta) = match self.open_candidate_for_read(&expected.sha256)? {
            CandidateCheck::Ready(path, meta) => (path, meta),
            CandidateCheck::Miss(reason) => return Ok(BlobReadOutcome::Miss(reason)),
        };

        let mut file = match File::open(&blob_path) {
            Ok(file) => file,
            Err(error) if error.kind() == ErrorKind::NotFound => {
                return Ok(BlobReadOutcome::Miss(BlobMissReason::Missing));
            }
            Err(error) => return Err(BlobStoreError::io(&blob_path, "open blob", &error)),
        };
        let open_meta = file
            .metadata()
            .map_err(|error| BlobStoreError::io(&blob_path, "stat open blob", &error))?;
        if let Some(reason) =
            verify_open_metadata(&blob_path, &link_meta, &open_meta, expected, self.format)
        {
            return Ok(BlobReadOutcome::Miss(reason));
        }

        let bytes = match self.format {
            BlobStorageFormat::RawV1 => {
                let prealloc = usize::try_from(expected.byte_len)
                    .unwrap_or(MAX_READ_PREALLOC)
                    .min(MAX_READ_PREALLOC);
                let mut bytes = Vec::with_capacity(prealloc);
                let read_limit = expected.byte_len.saturating_add(1);
                file.take(read_limit)
                    .read_to_end(&mut bytes)
                    .map_err(|error| BlobStoreError::io(&blob_path, "read blob", &error))?;
                bytes
            }
            BlobStorageFormat::EnvelopeV2 => {
                match decode_v2_to_vec(
                    &mut file,
                    open_meta.len(),
                    BlobEnvelopeLimits::default(),
                    Some(expected.byte_len),
                ) {
                    Ok((_header, decoded)) => decoded,
                    Err(error) => {
                        return Ok(BlobReadOutcome::Miss(envelope_error_to_miss(error)));
                    }
                }
            }
        };

        let actual_len = bytes.len() as u64;
        if actual_len != expected.byte_len {
            return Ok(BlobReadOutcome::Miss(BlobMissReason::LengthMismatch {
                expected: expected.byte_len,
                actual: actual_len,
            }));
        }
        let actual_sha256 = Sha256Hex::of_bytes(&bytes);
        if actual_sha256 != expected.sha256 {
            return Ok(BlobReadOutcome::Miss(BlobMissReason::DigestMismatch {
                expected: expected.sha256.clone(),
                actual: actual_sha256,
            }));
        }
        Ok(BlobReadOutcome::Hit(bytes))
    }

    /// Verify a blob's path safety, length, and SHA-256 by streaming without retaining its bytes.
    ///
    /// # Errors
    ///
    /// Returns [`BlobStoreError::InvalidDigest`] if `expected` fails format validation, or
    /// [`BlobStoreError::Io`] for unexpected filesystem I/O failures other than `NotFound`.
    pub fn verify_blob(
        &self,
        expected: &PayloadDigest,
    ) -> Result<BlobVerifyOutcome, BlobStoreError> {
        expected
            .validate("blob.payload_digest.sha256")
            .map_err(BlobStoreError::InvalidDigest)?;
        let (blob_path, link_meta) = match self.open_candidate_for_read(&expected.sha256)? {
            CandidateCheck::Ready(path, meta) => (path, meta),
            CandidateCheck::Miss(reason) => return Ok(BlobVerifyOutcome::Miss(reason)),
        };

        verify_blob_file(&blob_path, &link_meta, expected, self.format)
    }

    /// Return `true` only if the blob exists, is safely contained, and passes length + SHA-256 checks.
    ///
    /// # Errors
    ///
    /// Returns [`BlobStoreError::InvalidDigest`] if `expected` fails format validation, or
    /// [`BlobStoreError::Io`] for unexpected filesystem I/O failures other than `NotFound`.
    pub fn has_verified(&self, expected: &PayloadDigest) -> Result<bool, BlobStoreError> {
        self.verify_blob(expected).map(|outcome| outcome.is_valid())
    }

    fn ensure_root_dir(&self) -> Result<PathBuf, BlobStoreError> {
        fs::create_dir_all(&self.root)
            .map_err(|error| BlobStoreError::io(&self.root, "create store root", &error))?;
        let meta = fs::symlink_metadata(&self.root)
            .map_err(|error| BlobStoreError::io(&self.root, "lstat store root", &error))?;
        if !meta.file_type().is_dir() && !meta.file_type().is_symlink() {
            return Err(BlobStoreError::UnsafePath {
                path: self.root.clone(),
                detail: "store root is not a directory".to_owned(),
            });
        }
        fs::canonicalize(&self.root)
            .map_err(|error| BlobStoreError::io(&self.root, "canonicalize store root", &error))
    }

    fn open_candidate_for_read(
        &self,
        digest: &Sha256Hex,
    ) -> Result<CandidateCheck, BlobStoreError> {
        let canonical_root = match fs::canonicalize(&self.root) {
            Ok(root) => root,
            Err(error) if error.kind() == ErrorKind::NotFound => {
                return Ok(CandidateCheck::Miss(BlobMissReason::Missing));
            }
            Err(error) => {
                return Err(BlobStoreError::io(
                    &self.root,
                    "canonicalize store root",
                    &error,
                ));
            }
        };
        let shard = shard_prefix(digest);
        let filename = blob_file_name(digest);

        let blobs_dir = self.root.join(BLOBS_DIR_NAME);
        let expected_blobs = canonical_root.join(BLOBS_DIR_NAME);
        if let Some(miss) = check_container_for_read(&blobs_dir, &canonical_root, &expected_blobs)?
        {
            return Ok(CandidateCheck::Miss(miss));
        }

        let shard_dir = blobs_dir.join(shard);
        let expected_shard = expected_blobs.join(shard);
        if let Some(miss) = check_container_for_read(&shard_dir, &canonical_root, &expected_shard)?
        {
            return Ok(CandidateCheck::Miss(miss));
        }

        let blob_path = shard_dir.join(&filename);
        let expected_canonical = expected_shard.join(&filename);
        let link_meta = match fs::symlink_metadata(&blob_path) {
            Ok(meta) => meta,
            Err(error) if error.kind() == ErrorKind::NotFound => {
                return Ok(CandidateCheck::Miss(BlobMissReason::Missing));
            }
            Err(error) => return Err(BlobStoreError::io(&blob_path, "lstat blob", &error)),
        };
        if link_meta.file_type().is_symlink() {
            return Ok(CandidateCheck::Miss(BlobMissReason::SymlinkEscape {
                path: blob_path,
            }));
        }
        if !link_meta.file_type().is_file() {
            return Ok(CandidateCheck::Miss(BlobMissReason::NotRegularFile {
                path: blob_path,
            }));
        }
        let canonical_blob = match fs::canonicalize(&blob_path) {
            Ok(path) => path,
            Err(error) if error.kind() == ErrorKind::NotFound => {
                return Ok(CandidateCheck::Miss(BlobMissReason::Missing));
            }
            Err(error) => return Err(BlobStoreError::io(&blob_path, "canonicalize blob", &error)),
        };
        if !canonical_blob.starts_with(&canonical_root) || canonical_blob != expected_canonical {
            return Ok(CandidateCheck::Miss(BlobMissReason::ContainmentEscape {
                path: blob_path,
            }));
        }
        Ok(CandidateCheck::Ready(blob_path, link_meta))
    }
}

enum CandidateCheck {
    Ready(PathBuf, fs::Metadata),
    Miss(BlobMissReason),
}

enum TargetState {
    Missing,
    Valid,
    Corrupt(BlobMissReason),
    Changed,
    Unsafe(String),
}

struct StagingGuard {
    path: PathBuf,
    active: bool,
}

impl StagingGuard {
    const fn new(path: PathBuf) -> Self {
        Self { path, active: true }
    }

    const fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for StagingGuard {
    fn drop(&mut self) {
        if self.active {
            drop(fs::remove_file(&self.path));
        }
    }
}

fn shard_prefix(digest: &Sha256Hex) -> &str {
    &digest.as_str()[..SHARD_PREFIX_LEN]
}

fn blob_file_name(digest: &Sha256Hex) -> String {
    format!("{}.{BLOB_EXTENSION}", digest.as_str())
}

fn validated_blob_path(root: &Path, digest: &Sha256Hex) -> PathBuf {
    root.join(BLOBS_DIR_NAME)
        .join(shard_prefix(digest))
        .join(blob_file_name(digest))
}

fn verify_slice_matches(expected: &PayloadDigest, bytes: &[u8]) -> Result<(), BlobStoreError> {
    let actual_len = bytes.len() as u64;
    if actual_len != expected.byte_len {
        return Err(BlobStoreError::LengthMismatch {
            expected: expected.byte_len,
            actual: actual_len,
        });
    }
    let actual_sha256 = Sha256Hex::of_bytes(bytes);
    if actual_sha256 != expected.sha256 {
        return Err(BlobStoreError::DigestMismatch {
            expected: expected.sha256.clone(),
            actual: actual_sha256,
        });
    }
    Ok(())
}

fn check_container_for_read(
    path: &Path,
    canonical_root: &Path,
    expected_canonical: &Path,
) -> Result<Option<BlobMissReason>, BlobStoreError> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(error) if error.kind() == ErrorKind::NotFound => {
            return Ok(Some(BlobMissReason::Missing));
        }
        Err(error) => return Err(BlobStoreError::io(path, "lstat cache directory", &error)),
    };
    if meta.file_type().is_symlink() {
        return Ok(Some(BlobMissReason::SymlinkEscape {
            path: path.to_path_buf(),
        }));
    }
    if !meta.file_type().is_dir() {
        return Ok(Some(BlobMissReason::NotRegularFile {
            path: path.to_path_buf(),
        }));
    }
    let canonical = match fs::canonicalize(path) {
        Ok(canonical) => canonical,
        Err(error) if error.kind() == ErrorKind::NotFound => {
            return Ok(Some(BlobMissReason::Missing));
        }
        Err(error) => {
            return Err(BlobStoreError::io(
                path,
                "canonicalize cache directory",
                &error,
            ));
        }
    };
    if !canonical.starts_with(canonical_root) || canonical != expected_canonical {
        return Ok(Some(BlobMissReason::ContainmentEscape {
            path: path.to_path_buf(),
        }));
    }
    Ok(None)
}

fn ensure_safe_dir(
    root: &Path,
    canonical_root: &Path,
    components: &[&str],
) -> Result<PathBuf, BlobStoreError> {
    let mut current = root.to_path_buf();
    let mut expected_canonical = canonical_root.to_path_buf();

    for component in components {
        current.push(component);
        expected_canonical.push(component);

        match fs::symlink_metadata(&current) {
            Ok(meta) => validate_dir_metadata(&current, &meta)?,
            Err(error) if error.kind() == ErrorKind::NotFound => {
                match fs::create_dir(&current) {
                    Ok(()) => {}
                    Err(create_error) if create_error.kind() == ErrorKind::AlreadyExists => {}
                    Err(create_error) => {
                        return Err(BlobStoreError::io(
                            &current,
                            "create cache directory",
                            &create_error,
                        ));
                    }
                }
                let meta = fs::symlink_metadata(&current)
                    .map_err(|err| BlobStoreError::io(&current, "lstat cache directory", &err))?;
                validate_dir_metadata(&current, &meta)?;
            }
            Err(error) => {
                return Err(BlobStoreError::io(
                    &current,
                    "lstat cache directory",
                    &error,
                ));
            }
        }

        let canonical = fs::canonicalize(&current).map_err(|error| {
            BlobStoreError::io(&current, "canonicalize cache directory", &error)
        })?;
        if !canonical.starts_with(canonical_root) || canonical != expected_canonical {
            return Err(BlobStoreError::UnsafePath {
                path: current,
                detail: "cache directory escapes canonical store root".to_owned(),
            });
        }
    }

    Ok(current)
}

fn validate_dir_metadata(path: &Path, meta: &fs::Metadata) -> Result<(), BlobStoreError> {
    if meta.file_type().is_symlink() {
        return Err(BlobStoreError::UnsafePath {
            path: path.to_path_buf(),
            detail: "refusing symlink directory inside blob store".to_owned(),
        });
    }
    if !meta.file_type().is_dir() {
        return Err(BlobStoreError::UnsafePath {
            path: path.to_path_buf(),
            detail: "expected directory inside blob store".to_owned(),
        });
    }
    Ok(())
}

fn check_existing_for_publish(
    blob_path: &Path,
    canonical_root: &Path,
    expected_canonical: &Path,
    expected: &PayloadDigest,
    format: BlobStorageFormat,
) -> Result<Option<BlobPublishOutcome>, BlobStoreError> {
    match inspect_blob_target(
        blob_path,
        canonical_root,
        expected_canonical,
        expected,
        format,
    )? {
        TargetState::Valid => Ok(Some(BlobPublishOutcome::AlreadyPresent {
            path: blob_path.to_path_buf(),
        })),
        TargetState::Missing | TargetState::Corrupt(_) | TargetState::Changed => Ok(None),
        TargetState::Unsafe(detail) => Err(BlobStoreError::UnsafePath {
            path: blob_path.to_path_buf(),
            detail,
        }),
    }
}

fn resolve_existing_winner(
    tmp_path: &Path,
    blob_path: &Path,
    shard_dir: &Path,
    canonical_root: &Path,
    expected_canonical: &Path,
    expected: &PayloadDigest,
    format: BlobStorageFormat,
    durability: BlobDurability,
    guard: &mut StagingGuard,
) -> Result<BlobPublishOutcome, BlobStoreError> {
    for _ in 0..3 {
        match inspect_blob_target(
            blob_path,
            canonical_root,
            expected_canonical,
            expected,
            format,
        )? {
            TargetState::Valid => {
                return Ok(BlobPublishOutcome::AlreadyPresent {
                    path: blob_path.to_path_buf(),
                });
            }
            TargetState::Corrupt(reason) => {
                rename_into_place(tmp_path, blob_path, shard_dir, durability, guard)?;
                return Ok(BlobPublishOutcome::ReplacedCorrupt {
                    path: blob_path.to_path_buf(),
                    reason,
                });
            }
            TargetState::Missing => {
                rename_into_place(tmp_path, blob_path, shard_dir, durability, guard)?;
                return Ok(BlobPublishOutcome::Published {
                    path: blob_path.to_path_buf(),
                });
            }
            TargetState::Changed => {}
            TargetState::Unsafe(detail) => {
                return Err(BlobStoreError::UnsafePath {
                    path: blob_path.to_path_buf(),
                    detail,
                });
            }
        }
    }
    Err(BlobStoreError::UnsafePath {
        path: blob_path.to_path_buf(),
        detail: "blob destination changed repeatedly during verification".to_owned(),
    })
}

fn inspect_blob_target(
    blob_path: &Path,
    canonical_root: &Path,
    expected_canonical: &Path,
    expected: &PayloadDigest,
    format: BlobStorageFormat,
) -> Result<TargetState, BlobStoreError> {
    let link_meta = match fs::symlink_metadata(blob_path) {
        Ok(meta) => meta,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(TargetState::Missing),
        Err(error) => return Err(BlobStoreError::io(blob_path, "lstat blob target", &error)),
    };
    if link_meta.file_type().is_symlink() {
        return Ok(TargetState::Unsafe(
            "refusing symlink at blob destination".to_owned(),
        ));
    }
    if !link_meta.file_type().is_file() {
        return Ok(TargetState::Unsafe(
            "refusing non-regular file at blob destination".to_owned(),
        ));
    }
    let canonical = match fs::canonicalize(blob_path) {
        Ok(path) => path,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(TargetState::Missing),
        Err(error) => {
            return Err(BlobStoreError::io(
                blob_path,
                "canonicalize blob target",
                &error,
            ));
        }
    };
    if !canonical.starts_with(canonical_root) || canonical != expected_canonical {
        return Ok(TargetState::Unsafe(
            "blob destination escapes canonical store root".to_owned(),
        ));
    }

    match verify_blob_file(blob_path, &link_meta, expected, format)? {
        BlobVerifyOutcome::Valid => Ok(TargetState::Valid),
        BlobVerifyOutcome::Miss(BlobMissReason::Missing) => Ok(TargetState::Missing),
        BlobVerifyOutcome::Miss(BlobMissReason::ModifiedDuringRead { .. }) => {
            Ok(TargetState::Changed)
        }
        BlobVerifyOutcome::Miss(
            reason @ (BlobMissReason::LengthMismatch { .. }
            | BlobMissReason::DigestMismatch { .. }
            | BlobMissReason::InvalidEnvelope { .. }),
        ) => Ok(TargetState::Corrupt(reason)),
        BlobVerifyOutcome::Miss(reason) => Ok(TargetState::Unsafe(reason.to_string())),
    }
}

fn verify_blob_file(
    blob_path: &Path,
    link_meta: &fs::Metadata,
    expected: &PayloadDigest,
    format: BlobStorageFormat,
) -> Result<BlobVerifyOutcome, BlobStoreError> {
    let mut file = match File::open(blob_path) {
        Ok(file) => file,
        Err(error) if error.kind() == ErrorKind::NotFound => {
            return Ok(BlobVerifyOutcome::Miss(BlobMissReason::Missing));
        }
        Err(error) => return Err(BlobStoreError::io(blob_path, "open blob", &error)),
    };
    let open_meta = file
        .metadata()
        .map_err(|error| BlobStoreError::io(blob_path, "stat open blob", &error))?;
    if let Some(reason) = verify_open_metadata(blob_path, link_meta, &open_meta, expected, format) {
        return Ok(BlobVerifyOutcome::Miss(reason));
    }

    match verify_reader(&mut file, blob_path, open_meta.len(), expected, format)? {
        None => Ok(BlobVerifyOutcome::Valid),
        Some(reason) => Ok(BlobVerifyOutcome::Miss(reason)),
    }
}

fn verify_open_metadata(
    blob_path: &Path,
    link_meta: &fs::Metadata,
    open_meta: &fs::Metadata,
    expected: &PayloadDigest,
    format: BlobStorageFormat,
) -> Option<BlobMissReason> {
    if !open_meta.file_type().is_file() {
        return Some(BlobMissReason::NotRegularFile {
            path: blob_path.to_path_buf(),
        });
    }
    if !same_file_identity(link_meta, open_meta) {
        return Some(BlobMissReason::ModifiedDuringRead {
            path: blob_path.to_path_buf(),
        });
    }
    let actual_len = open_meta.len();
    match format {
        BlobStorageFormat::RawV1 => {
            if actual_len != expected.byte_len {
                return Some(BlobMissReason::LengthMismatch {
                    expected: expected.byte_len,
                    actual: actual_len,
                });
            }
        }
        BlobStorageFormat::EnvelopeV2 => {
            let max_stored = BlobEnvelopeLimits::default().max_stored_bytes;
            if actual_len > max_stored {
                return Some(BlobMissReason::InvalidEnvelope {
                    detail: format!(
                        "v2 blob envelope stored size {actual_len} bytes exceeds bound {max_stored} bytes"
                    ),
                });
            }
        }
    }
    None
}

fn verify_reader(
    reader: &mut impl Read,
    path: &Path,
    on_disk_len: u64,
    expected: &PayloadDigest,
    format: BlobStorageFormat,
) -> Result<Option<BlobMissReason>, BlobStoreError> {
    match format {
        BlobStorageFormat::RawV1 => verify_raw_reader(reader, path, expected),
        BlobStorageFormat::EnvelopeV2 => verify_v2_reader(reader, on_disk_len, expected),
    }
}

fn verify_raw_reader(
    reader: &mut impl Read,
    path: &Path,
    expected: &PayloadDigest,
) -> Result<Option<BlobMissReason>, BlobStoreError> {
    let mut hasher = handroll::Sha256::new();
    let mut buffer = [0_u8; HASH_READ_BUFFER_LEN];
    let mut total_bytes: u64 = 0;

    loop {
        let read_len = reader
            .read(&mut buffer)
            .map_err(|error| BlobStoreError::io(path, "read blob", &error))?;
        if read_len == 0 {
            break;
        }
        total_bytes = total_bytes.saturating_add(read_len as u64);
        hasher.update(&buffer[..read_len]);
        if total_bytes > expected.byte_len {
            return Ok(Some(BlobMissReason::LengthMismatch {
                expected: expected.byte_len,
                actual: total_bytes,
            }));
        }
    }

    if total_bytes != expected.byte_len {
        return Ok(Some(BlobMissReason::LengthMismatch {
            expected: expected.byte_len,
            actual: total_bytes,
        }));
    }
    let actual_sha256 = Sha256Hex::from_hasher(hasher);
    if actual_sha256 != expected.sha256 {
        return Ok(Some(BlobMissReason::DigestMismatch {
            expected: expected.sha256.clone(),
            actual: actual_sha256,
        }));
    }
    Ok(None)
}

fn verify_v2_reader(
    reader: &mut impl Read,
    on_disk_len: u64,
    expected: &PayloadDigest,
) -> Result<Option<BlobMissReason>, BlobStoreError> {
    let mut hasher = handroll::Sha256::new();
    let mut total_bytes: u64 = 0;
    if let Err(error) = stream_decode_v2_reader(
        reader,
        on_disk_len,
        BlobEnvelopeLimits::default(),
        Some(expected.byte_len),
        |chunk| {
            hasher.update(chunk);
            total_bytes = total_bytes.saturating_add(chunk.len() as u64);
        },
    ) {
        return Ok(Some(envelope_error_to_miss(error)));
    }
    if total_bytes != expected.byte_len {
        return Ok(Some(BlobMissReason::LengthMismatch {
            expected: expected.byte_len,
            actual: total_bytes,
        }));
    }
    let actual_sha256 = Sha256Hex::from_hasher(hasher);
    if actual_sha256 != expected.sha256 {
        return Ok(Some(BlobMissReason::DigestMismatch {
            expected: expected.sha256.clone(),
            actual: actual_sha256,
        }));
    }
    Ok(None)
}

fn envelope_error_to_miss(error: BlobEnvelopeError) -> BlobMissReason {
    match error {
        BlobEnvelopeError::ExpectedLengthMismatch { expected, declared } => {
            BlobMissReason::LengthMismatch {
                expected,
                actual: declared,
            }
        }
        BlobEnvelopeError::DecodedLengthMismatch { expected, actual } => {
            BlobMissReason::LengthMismatch { expected, actual }
        }
        other => BlobMissReason::InvalidEnvelope {
            detail: other.to_string(),
        },
    }
}

fn verify_staged_descriptor(
    file: &mut File,
    tmp_path: &Path,
    expected: &PayloadDigest,
    format: BlobStorageFormat,
) -> Result<(), BlobStoreError> {
    let meta = file
        .metadata()
        .map_err(|error| BlobStoreError::io(tmp_path, "stat staging blob", &error))?;
    if !meta.file_type().is_file() {
        return Err(BlobStoreError::UnsafePath {
            path: tmp_path.to_path_buf(),
            detail: "staging file is not a regular file".to_owned(),
        });
    }
    file.seek(SeekFrom::Start(0))
        .map_err(|error| BlobStoreError::io(tmp_path, "rewind staging blob", &error))?;

    match verify_reader(file, tmp_path, meta.len(), expected, format)? {
        None => Ok(()),
        Some(BlobMissReason::LengthMismatch { expected, actual }) => {
            Err(BlobStoreError::LengthMismatch { expected, actual })
        }
        Some(BlobMissReason::DigestMismatch { expected, actual }) => {
            Err(BlobStoreError::DigestMismatch { expected, actual })
        }
        Some(other) => Err(BlobStoreError::UnsafePath {
            path: tmp_path.to_path_buf(),
            detail: other.to_string(),
        }),
    }
}

fn create_staging_file(
    tmp_dir: &Path,
    digest: &Sha256Hex,
) -> Result<(PathBuf, File), BlobStoreError> {
    let pid = std::process::id();
    let prefix = &digest.as_str()[..TEMP_DIGEST_PREFIX_LEN];

    for _ in 0..MAX_TEMP_CREATE_ATTEMPTS {
        let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = tmp_dir.join(format!("stage-{pid}-{seq}-{prefix}.tmp"));
        match OpenOptions::new()
            .write(true)
            .read(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((candidate, file)),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
            Err(error) => {
                return Err(BlobStoreError::io(
                    &candidate,
                    "create staging blob",
                    &error,
                ));
            }
        }
    }

    Err(BlobStoreError::TempFileAllocationFailed {
        dir: tmp_dir.to_path_buf(),
    })
}

fn rename_into_place(
    tmp_path: &Path,
    blob_path: &Path,
    shard_dir: &Path,
    durability: BlobDurability,
    guard: &mut StagingGuard,
) -> Result<(), BlobStoreError> {
    fs::rename(tmp_path, blob_path)
        .map_err(|error| BlobStoreError::io(blob_path, "rename staging blob", &error))?;
    guard.disarm();
    if durability == BlobDurability::Durable {
        sync_dir_best_effort(shard_dir);
    }
    Ok(())
}

#[cfg(unix)]
fn same_file_identity(first: &fs::Metadata, second: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    first.dev() == second.dev() && first.ino() == second.ino()
}

#[cfg(not(unix))]
fn same_file_identity(_first: &fs::Metadata, _second: &fs::Metadata) -> bool {
    true
}

#[cfg(unix)]
fn sync_dir_best_effort(dir: &Path) {
    if let Ok(handle) = File::open(dir) {
        drop(handle.sync_all());
    }
}

#[cfg(not(unix))]
fn sync_dir_best_effort(_dir: &Path) {}

#[cfg(test)]
#[path = "blob_store_test.rs"]
mod blob_store_test;
