//! Release discovery and managed binary installation for update/uninstall/versions commands.
//!
//! This is product tooling, not compiler analysis or a language-package resolver. CLI argument
//! records arrive from clap; release metadata and assets arrive from GitHub or an explicit asset
//! mirror. The managed layout uses versioned binaries and a relative active symlink:
//!
//! ```text
//! <prefix>/bin/faber-danger-zone-123456789abc
//! <prefix>/bin/faber-danger-zone -> faber-danger-zone-123456789abc
//! <prefix>/bin/faber-edge-a1b2c3d4e5f6
//! <prefix>/bin/faber-edge-998877665544
//! <prefix>/bin/faber-edge -> faber-edge-a1b2c3d4e5f6
//! <prefix>/bin/faber-1.14.0
//! <prefix>/bin/faber-1.13.0
//! <prefix>/bin/faber -> faber-1.14.0
//! ```
//!
//! Without a prefix, directory resolution requires a sibling `faber` symlink beside the running
//! executable; an explicit prefix selects its `bin` subdirectory without that check. Release-list
//! selection ignores drafts/prereleases and compares semver within a bounded page scan. An exact
//! version bypasses discovery; an existing versioned file is reused without re-verification.
//! Rolling modes (`--edge` for corpus-verified `faber-edge`, `--danger-zone` for unverified hourly
//! `faber-danger-zone`) target their rolling prerelease tag, verify archive and provenance digests
//! before saving each distinct build as `faber-<channel>-<sha256-12>` and updating the relative
//! `faber-<channel>` symlink atomically, and skip downloading when the matching cached binary is
//! already present locally (matching `binarySha256`). Earlier rolling downloads remain on disk so
//! the channel symlink can be flipped back locally if a newer build breaks.
//!
//! New assets are buffered, their SHA-256 is compared to the companion checksum before any install
//! writes, and only the archive's regular `bin/faber` member is extracted. The checksum is an
//! integrity check against the chosen asset source, not an independent signature or executable
//! validation. A staged binary rename precedes a separately atomic Unix symlink rename; the whole
//! operation is not transactional or locked against concurrent updaters, and no durability sync is
//! requested. No downloaded script or external tool is executed. HTTP requests attach the first
//! nonempty `GITHUB_TOKEN`/`GH_TOKEN` to the initial URL even for a custom asset host; selecting a
//! mirror is therefore a credential-trust decision as well as an artifact-trust decision. Local
//! mirrors read files without HTTP credentials.
//!
//! Helpers return message/status errors, while command dispatch prints progress/errors and may
//! terminate the process. Install destination writes use `CANT_CREATE`; local read failures use
//! `NO_INPUT`; other update failures normally use `FAILURE`. Uninstall can leave partial removals.
//! Check mode still uses the network but never inspects or changes the install: it exits 1 when a
//! newer release exists, 2 on lookup/version failure, and otherwise returns success. Arguments are
//! exposed by `cli` and dispatched by `commands/mod.rs`; `faber_leaf::http::fetch` owns HTTP/TLS
//! and redirect handling, while compiler/package flows do not participate here.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use clap::Args;
use faber_cli::package::release_registry::{
    self, Catalog, FaberCompatibility, FetchError, InstallOptions, LiveTransport, PackageRole,
    PackageSyncReport, PackageSyncStatus, RegistryTransport, ScopedInstallOutcome, ScopedSpec,
};
use handroll::{Sha256, sha256_hex};
use semver::Version;
use serde::Deserialize;

/// An updater failure and the exit status that names its class. A failure with no known class
/// (`From<String>`) is [`FAILURE`](faber_cli::exit_status::FAILURE); a file or directory the
/// install could not write is [`CANT_CREATE`](faber_cli::exit_status::CANT_CREATE).
#[derive(Debug)]
pub(crate) struct UpdateError {
    /// Process class chosen by the handler; this error does not itself exit or print.
    status: i32,
    /// User-facing cause, without an `error:` prefix.
    pub(crate) message: String,
}

impl UpdateError {
    /// Keep destination write failures distinct from download, checksum, and archive failures.
    fn cant_create(message: String) -> Self {
        Self {
            status: faber_cli::exit_status::CANT_CREATE,
            message,
        }
    }
}

impl From<String> for UpdateError {
    /// Classify a message with no explicit filesystem policy as an ordinary update failure.
    fn from(message: String) -> Self {
        Self {
            status: faber_cli::exit_status::FAILURE,
            message,
        }
    }
}

impl std::fmt::Display for UpdateError {
    /// Leave prefixes and output destinations to the command boundary.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::ops::Deref for UpdateError {
    /// The message view supports string inspection without discarding the stored exit class.
    type Target = str;

    /// Borrow only the message; status classification remains on the error itself.
    fn deref(&self) -> &str {
        &self.message
    }
}

/// Release repository that hosts the public `faber-v*` releases.
const RELEASES_REPO: &str = "faberlang/releases";
/// GitHub release list endpoint for the public release repository.
const RELEASES_API: &str = "https://api.github.com/repos/faberlang/releases/releases";
/// Release tag for corpus-verified rolling builds of `main` in `RELEASES_REPO`.
const EDGE_TAG: &str = "faber-edge";
/// Release tag for unverified hourly rolling builds of `main` in `RELEASES_REPO`.
const DANGER_ZONE_TAG: &str = "faber-danger-zone";
/// GitHub single-tag release endpoint for the rolling edge channel.
const EDGE_RELEASE_API: &str =
    "https://api.github.com/repos/faberlang/releases/releases/tags/faber-edge";
/// GitHub single-tag release endpoint for the rolling danger-zone channel.
const DANGER_ZONE_RELEASE_API: &str =
    "https://api.github.com/repos/faberlang/releases/releases/tags/faber-danger-zone";
/// Managed symlink (or legacy regular file) name for the rolling edge slot inside `<prefix>/bin`.
pub(crate) const EDGE_BINARY_NAME: &str = "faber-edge";
/// Managed symlink name for the rolling danger-zone slot inside `<prefix>/bin`.
pub(crate) const DANGER_ZONE_BINARY_NAME: &str = "faber-danger-zone";
/// Filename prefix for locally cached edge binaries (`faber-edge-<sha256-12>`).
const EDGE_HASH_PREFIX: &str = "faber-edge-";
/// Filename prefix for locally cached danger-zone binaries (`faber-danger-zone-<sha256-12>`).
const DANGER_ZONE_HASH_PREFIX: &str = "faber-danger-zone-";
/// Number of lowercase hex characters from `binarySha256` appended to cached rolling filenames.
pub(crate) const EDGE_HASH_LEN: usize = 12;

/// Rolling prerelease channel managed by `faber update`, `faber uninstall`, and `faber versions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RollingChannel {
    /// Corpus-verified rolling build of `main` (`faber-edge`).
    Edge,
    /// Unverified hourly rolling build of `main` (`faber-danger-zone`).
    DangerZone,
}

impl RollingChannel {
    /// All recognized rolling channels in `faber versions` display order.
    pub(crate) const ALL: [Self; 2] = [Self::Edge, Self::DangerZone];

    /// CLI flag selecting this rolling channel.
    pub(crate) const fn flag(self) -> &'static str {
        match self {
            Self::Edge => "--edge",
            Self::DangerZone => "--danger-zone",
        }
    }

    /// Short human label used in status lines and `faber versions`.
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Edge => "edge",
            Self::DangerZone => "danger-zone",
        }
    }

    /// GitHub release tag inside `faberlang/releases`.
    pub(crate) const fn release_tag(self) -> &'static str {
        match self {
            Self::Edge => EDGE_TAG,
            Self::DangerZone => DANGER_ZONE_TAG,
        }
    }

    /// GitHub single-tag release API endpoint.
    pub(crate) const fn release_api_url(self) -> &'static str {
        match self {
            Self::Edge => EDGE_RELEASE_API,
            Self::DangerZone => DANGER_ZONE_RELEASE_API,
        }
    }

    /// Managed slot basename inside `<prefix>/bin`, including `.exe` on Windows.
    pub(crate) fn slot_file_name(self) -> String {
        format!("{}{EXE_SUFFIX}", self.binary_name())
    }

    /// Managed symlink basename inside `<prefix>/bin`.
    pub(crate) const fn binary_name(self) -> &'static str {
        match self {
            Self::Edge => EDGE_BINARY_NAME,
            Self::DangerZone => DANGER_ZONE_BINARY_NAME,
        }
    }

    /// Filename prefix for cached hashed builds (`faber-<channel>-<sha256-12>`).
    pub(crate) const fn hash_prefix(self) -> &'static str {
        match self {
            Self::Edge => EDGE_HASH_PREFIX,
            Self::DangerZone => DANGER_ZONE_HASH_PREFIX,
        }
    }

    /// Per-platform metadata filename prefix (`<prefix><triple>.json`).
    pub(crate) const fn metadata_prefix(self) -> &'static str {
        match self {
            Self::Edge => "edge-",
            Self::DangerZone => "danger-zone-",
        }
    }

    /// Temporary symlink filename used for atomic replacement of the channel link.
    #[cfg(unix)]
    const fn staged_link_name(self) -> &'static str {
        match self {
            Self::Edge => ".faber-edge.link.tmp",
            Self::DangerZone => ".faber-danger-zone.link.tmp",
        }
    }
}
/// Download base for a release tag (`<base>/<tag>/<asset>`).
const DOWNLOAD_BASE: &str = "https://github.com/faberlang/releases/releases/download";
/// Release tags for this component start with this prefix.
const TAG_PREFIX: &str = "faber-v";
/// Bound release-list requests while looking past unrelated component releases. More recent Faber
/// releases outside these pages are not discovered.
const MAX_RELEASE_PAGES: usize = 5;
/// Maximum buffered HTTP response body in bytes, including release-list pages and assets. Limits
/// download buffering, not local-file reads or decompressed archive size.
const MAX_DOWNLOAD_BYTES: usize = 256 << 20;

/// Command-line policy for release checking or installation.
///
/// Clap rejects `check` with `version` and mutually exclusive channel selectors (`edge`,
/// `danger_zone`, `version`); direct Rust construction does not enforce those conflicts. Check
/// mode ignores all install/mirror options. Otherwise the handler resolves a release (or the
/// rolling `faber-edge` / `faber-danger-zone` build when `--edge` or `--danger-zone` is set),
/// selects a supported host triple, stages missing or updated binaries, and switches the active
/// link. In-place activation is not based on which version is newest: an exact version can
/// intentionally roll back, and already-installed semver binaries are trusted by path rather than
/// checked again.
#[derive(Args, Debug)]
pub struct UpdateArgs {
    /// Report whether a newer public release (or newer rolling build with `--edge` /
    /// `--danger-zone`) exists; do not install. Uses the running binary's build version (or
    /// embedded commit for rolling channels) and the public release API, not the active symlink.
    #[arg(long, conflicts_with = "version")]
    pub check: bool,

    /// Install the latest corpus-verified rolling `faber-edge` prerelease (promoted from hourly
    /// `main` builds once lean corpus and native emitter checks pass) into the `faber-edge` slot.
    /// Combined with `--check`, compares the running binary's embedded build commit against the
    /// latest edge build for this platform.
    #[arg(long, conflicts_with_all = ["version", "danger_zone"])]
    pub edge: bool,

    /// Install the latest unverified hourly `faber-danger-zone` prerelease (newest raw hourly
    /// build of `main`, ahead of corpus verification) into the `faber-danger-zone` slot.
    /// Combined with `--check`, compares the running binary's embedded build commit against the
    /// latest danger-zone build for this platform.
    #[arg(long = "danger-zone", conflicts_with_all = ["version", "edge"])]
    pub danger_zone: bool,

    /// Install this exact semver version, including switching versions or rolling back. `None`
    /// selects the newest stable release visible in the bounded public release-list scan. Supplied
    /// versions are parsed as-is; tags/prefixes are not stripped.
    #[arg(long, value_name = "VERSION")]
    pub version: Option<String>,

    /// Release asset base URL or directory (default: the public release host). `None` uses GitHub
    /// downloads; `<base>/faber-v<version>/<asset>` (or `<base>/faber-edge/<asset>` /
    /// `<base>/faber-danger-zone/<asset>` for rolling channels) is appended. This changes asset
    /// retrieval only, not latest-release discovery or check mode. HTTP mirror requests receive
    /// the configured GitHub token as well, so callers must trust the destination before supplying
    /// it.
    #[arg(long = "base-url", value_name = "URL")]
    pub base_url: Option<String>,

    /// Install prefix; `faber-<version>`, `faber-edge`, `faber-danger-zone`, and the `faber`
    /// symlink live under `<PREFIX>/bin`. `None` uses the running executable's parent only if a
    /// sibling `faber` symlink is present; it does not guess a prefix for an unmanaged binary.
    #[arg(long, value_name = "DIR")]
    pub prefix: Option<PathBuf>,

    /// Additionally install requested emitters alongside the faber update
    /// (comma-separated target names like `rust,ts`, scoped `@owner/package[@ver]` specs, or `all`).
    #[arg(
        long = "with-emitters",
        value_name = "TARGETS",
        conflicts_with_all = ["no_emitters", "check"]
    )]
    pub with_emitters: Option<String>,

    /// Switch only the `faber` binary and skip syncing `~/.faber/emitters/` and managed libraries.
    #[arg(long = "no-emitters", conflicts_with = "with_emitters")]
    pub no_emitters: bool,
}

impl UpdateArgs {
    /// Return the selected rolling channel, if `--edge` or `--danger-zone` is set.
    pub(crate) const fn rolling_channel(&self) -> Option<RollingChannel> {
        if self.danger_zone {
            Some(RollingChannel::DangerZone)
        } else if self.edge {
            Some(RollingChannel::Edge)
        } else {
            None
        }
    }
}

/// Selection and location of managed binaries to remove.
///
/// Clap rejects conflicting selectors (`all`, `edge`, `danger_zone`, `version`). With none
/// supplied, the active symlink's managed target (`faber-<semver>`, `faber-edge`, or
/// `faber-danger-zone`) is selected; removal does not automatically activate another remaining
/// version.
#[derive(Args, Debug)]
pub struct UninstallArgs {
    /// Remove one exact semver version; `None` selects the active version unless `all`, `edge`,
    /// or `danger_zone` is set. An already missing versioned file is reported but not treated as
    /// an error.
    #[arg(long, value_name = "VERSION")]
    pub version: Option<String>,

    /// Remove the installed rolling `faber-edge` symlink and all cached `faber-edge-<hash>`
    /// binaries (and unlink `bin/faber` when active). Already-missing edge files are reported
    /// without failing.
    #[arg(long, conflicts_with_all = ["version", "all", "danger_zone"])]
    pub edge: bool,

    /// Remove the installed rolling `faber-danger-zone` symlink and all cached
    /// `faber-danger-zone-<hash>` binaries (and unlink `bin/faber` when active). Already-missing
    /// danger-zone files are reported without failing.
    #[arg(long = "danger-zone", conflicts_with_all = ["version", "all", "edge"])]
    pub danger_zone: bool,

    /// Remove all recognized managed binaries (`faber-<semver>`, `faber-edge`,
    /// `faber-danger-zone`, and cached rolling builds) and the `faber` symlink. Leaves an ordinary
    /// file named `faber` alone. Direct Rust construction with multiple selectors gives `all`
    /// precedence, though clap rejects those combinations.
    #[arg(long, conflicts_with = "version")]
    pub all: bool,

    /// Install prefix whose `bin` directory is examined. `None` requires a sibling `faber` symlink
    /// beside the running executable.
    #[arg(long, value_name = "DIR")]
    pub prefix: Option<PathBuf>,
}

impl UninstallArgs {
    /// Return the explicitly requested rolling channel to remove, if any.
    pub(crate) const fn rolling_channel(&self) -> Option<RollingChannel> {
        if self.danger_zone {
            Some(RollingChannel::DangerZone)
        } else if self.edge {
            Some(RollingChannel::Edge)
        } else {
            None
        }
    }
}

/// Location of the managed install to list, without network access or modifications.
///
/// Lists rolling channels (`edge`, `danger-zone`, when installed) followed by recognized semver
/// filenames newest first and marks the active symlink basename when it matches. An
/// unreadable/missing directory appears as an empty inventory.
#[derive(Args, Debug)]
pub struct VersionsArgs {
    /// Install prefix whose `bin` directory is examined. `None` requires a sibling `faber` symlink
    /// beside the running executable.
    #[arg(long, value_name = "DIR")]
    pub prefix: Option<PathBuf>,
}

/// One managed binary entry in `<prefix>/bin`: a rolling channel slot, a cached hashed rolling
/// build, or a semver release.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum InstalledTarget {
    /// Rolling channel slot (`faber-edge` or `faber-danger-zone`, symlink to cached build, or legacy regular file).
    Rolling(RollingChannel),
    /// Cached `faber-<channel>-<sha256-12>` binary retained for local rollback.
    RollingBuild(RollingChannel, String),
    /// Immutable `faber-<semver>` release binary.
    Release(Version),
}

/// Executable filename suffix for the running platform (`".exe"` on Windows, `""` on Unix).
const EXE_SUFFIX: &str = std::env::consts::EXE_SUFFIX;

/// Strip a trailing `.exe` suffix (ASCII case-insensitive) so inventory and target parsing accept
/// both Unix (`faber-1.38.0`) and Windows (`faber-1.38.0.exe`) managed filenames uniformly.
fn strip_exe_suffix(name: &str) -> &str {
    name.get(..name.len().saturating_sub(4))
        .filter(|_| {
            name.get(name.len().saturating_sub(4)..)
                .is_some_and(|suffix| suffix.eq_ignore_ascii_case(".exe"))
        })
        .unwrap_or(name)
}

/// Canonical managed filename for one release binary (`faber-<semver>` on Unix,
/// `faber-<semver>.exe` on Windows).
pub(crate) fn release_binary_file_name(version: &Version) -> String {
    format!("faber-{version}{EXE_SUFFIX}")
}

impl InstalledTarget {
    /// Basename inside `<prefix>/bin`.
    pub(crate) fn file_name(&self) -> String {
        match self {
            Self::Rolling(channel) => channel.slot_file_name(),
            Self::RollingBuild(channel, hash) => {
                format!("{}{hash}{EXE_SUFFIX}", channel.hash_prefix())
            }
            Self::Release(version) => release_binary_file_name(version),
        }
    }

    /// Short display label used by `faber versions` and `faber uninstall`.
    pub(crate) fn display_name(&self) -> String {
        match self {
            Self::Rolling(channel) => channel.label().to_owned(),
            Self::RollingBuild(channel, hash) => format!("{}{hash}", channel.hash_prefix()),
            Self::Release(version) => version.to_string(),
        }
    }

    /// Parse a managed symlink/marker basename (`faber-edge`, `faber-danger-zone`, their cached
    /// builds, or `faber-<semver>`, with or without a `.exe` suffix).
    pub(crate) fn from_file_name(name: &str) -> Option<Self> {
        let stem = strip_exe_suffix(name);
        for channel in RollingChannel::ALL {
            if stem == channel.binary_name() {
                return Some(Self::Rolling(channel));
            }
            if let Some(hash) = parse_rolling_cached_hash(channel, name) {
                return Some(Self::RollingBuild(channel, hash.to_owned()));
            }
        }
        stem.strip_prefix("faber-")
            .and_then(|raw| Version::parse(raw).ok())
            .map(Self::Release)
    }
}

/// Format the cached filename `faber-<channel>-<sha256-12>` (plus `.exe` on Windows) for a
/// verified binary SHA-256 digest.
pub(crate) fn rolling_binary_file_name(channel: RollingChannel, binary_sha256: &str) -> String {
    let end = binary_sha256
        .char_indices()
        .nth(EDGE_HASH_LEN)
        .map_or(binary_sha256.len(), |(index, _)| index);
    format!(
        "{}{}{EXE_SUFFIX}",
        channel.hash_prefix(),
        binary_sha256[..end].to_ascii_lowercase()
    )
}

/// Format the cached filename `faber-edge-<sha256-12>` for a verified binary SHA-256 digest.
#[cfg(test)]
pub(crate) fn edge_binary_file_name(binary_sha256: &str) -> String {
    rolling_binary_file_name(RollingChannel::Edge, binary_sha256)
}

/// Extract the 12-character lowercase hex hash from a cached `faber-<channel>-<sha256-12>`
/// filename (accepting an optional `.exe` suffix).
pub(crate) fn parse_rolling_cached_hash(channel: RollingChannel, file_name: &str) -> Option<&str> {
    let stem = strip_exe_suffix(file_name);
    let hash = stem.strip_prefix(channel.hash_prefix())?;
    if hash.len() != EDGE_HASH_LEN {
        return None;
    }
    hash.bytes()
        .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        .then_some(hash)
}

/// Extract the 12-character lowercase hex hash from a cached `faber-edge-<sha256-12>` filename.
#[cfg(test)]
pub(crate) fn parse_edge_cached_hash(file_name: &str) -> Option<&str> {
    parse_rolling_cached_hash(RollingChannel::Edge, file_name)
}

/// One release row from the GitHub release list.
#[derive(Debug, Deserialize)]
pub(crate) struct ReleaseJson {
    /// Tag spelling; only `faber-v` followed by parseable semver is considered.
    pub(crate) tag_name: String,
    #[serde(default)]
    /// Draft marker; absent JSON fields default to false.
    pub(crate) draft: bool,
    #[serde(default)]
    /// Host prerelease marker; semver prerelease suffixes are also rejected independently.
    pub(crate) prerelease: bool,
    #[serde(default)]
    /// Human-facing release URL used for check-mode output; absent fields default to empty.
    pub(crate) html_url: String,
}

/// One asset row on a GitHub release object.
#[derive(Debug, Deserialize)]
pub(crate) struct ReleaseAssetJson {
    /// Uploaded asset filename.
    pub(crate) name: String,
}

/// Single-tag release payload returned by `GET .../releases/tags/faber-edge`.
#[derive(Debug, Deserialize)]
pub(crate) struct EdgeReleaseJson {
    /// Tag spelling returned by GitHub (expected to be `faber-edge`).
    pub(crate) tag_name: String,
    #[serde(default)]
    /// Draft marker; drafts are refused.
    pub(crate) draft: bool,
    #[serde(default)]
    /// Human-facing release URL used for check-mode output; absent fields default to empty.
    pub(crate) html_url: String,
    #[serde(default)]
    /// Uploaded asset filenames for all platforms.
    pub(crate) assets: Vec<ReleaseAssetJson>,
}

/// Per-platform rolling metadata file `edge-<triple>.json` uploaded to `faber-edge`.
#[derive(Debug, Deserialize)]
pub(crate) struct EdgeMetadataJson {
    #[serde(default)]
    /// Full git commit SHA built into this edge release.
    pub(crate) sha: String,
    #[serde(default)]
    /// UTC ISO-8601 build timestamp, when recorded.
    pub(crate) built_at: String,
}

/// Provenance receipt `faber-v<version>-<triple>.identity.json` uploaded beside each archive.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct IdentityJson {
    #[serde(default)]
    /// Archive filename the receipt describes.
    pub(crate) archive: String,
    #[serde(default)]
    /// Expected lowercase SHA-256 digest of the `.tar.gz` archive.
    pub(crate) archive_sha256: String,
    #[serde(default)]
    /// Expected lowercase SHA-256 digest of the extracted `bin/faber` binary.
    pub(crate) binary_sha256: String,
    #[serde(default)]
    /// Full git commit SHA the binary was built from.
    pub(crate) source_commit: String,
    #[serde(default, alias = "schema_versions")]
    /// Optional compiler IR schema versions recorded in the release receipt.
    pub(crate) schema_versions: BTreeMap<String, u32>,
    #[serde(default, alias = "protocol_version")]
    /// Optional external emitter protocol version recorded in the release receipt.
    pub(crate) protocol_version: Option<u32>,
}

/// Selected stable release metadata; the version and tag describe the same accepted list row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PublicRelease {
    /// Semver parsed from the component tag, with no prerelease suffix.
    pub(crate) version: Version,
    /// Original component-prefixed tag, retained for user output.
    pub(crate) tag: String,
    /// Host-provided release page URL, possibly empty; not used for asset retrieval.
    pub(crate) url: String,
}

/// Asset names selected from a rolling channel release (`faber-edge` or `faber-danger-zone`) for
/// one host triple, before fetching asset contents.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EdgeAssetSelection {
    /// Rolling channel the assets were selected from.
    pub(crate) channel: RollingChannel,
    /// Semver embedded in the archive filename (`faber-v<version>-<triple>.tar.gz`).
    pub(crate) version: Version,
    /// Release tag (`faber-edge` or `faber-danger-zone`).
    pub(crate) tag: String,
    /// Human-facing release page URL, possibly empty.
    pub(crate) url: String,
    /// Selected archive filename (`faber-v<version>-<triple>.tar.gz`).
    pub(crate) archive_name: String,
    /// Companion checksum filename (`<archive_name>.sha256`).
    pub(crate) checksum_name: String,
    /// Matching `faber-v<version>-<triple>.identity.json` asset name (required for provenance).
    pub(crate) identity_name: String,
    /// Platform `<channel>-<triple>.json` asset name, when listed.
    pub(crate) metadata_name: Option<String>,
}

/// Resolved rolling channel release ready for `--check` reporting or installation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EdgeRelease {
    /// Rolling channel this release belongs to (`edge` or `danger-zone`).
    pub(crate) channel: RollingChannel,
    /// Crate semver from the archive filename.
    pub(crate) version: Version,
    /// Release tag (`faber-edge` or `faber-danger-zone`).
    pub(crate) tag: String,
    /// Human-facing release page URL, possibly empty.
    pub(crate) url: String,
    /// Selected archive filename (`faber-v<version>-<triple>.tar.gz`).
    pub(crate) archive_name: String,
    /// Companion checksum filename (`<archive_name>.sha256`).
    pub(crate) checksum_name: String,
    /// Full git commit SHA from the required `identity.json` receipt.
    pub(crate) commit: String,
    /// UTC build timestamp from `<channel>-<triple>.json`, when supplied.
    pub(crate) built_at: Option<String>,
    /// Expected lowercase archive SHA-256 from the required `identity.json` receipt.
    pub(crate) archive_sha256: String,
    /// Expected lowercase extracted binary SHA-256 from the required `identity.json` receipt.
    pub(crate) binary_sha256: String,
    /// Optional compiler IR schema versions from `identity.json`, when recorded.
    pub(crate) schema_versions: BTreeMap<String, u32>,
    /// Optional external emitter protocol version from `identity.json`, when recorded.
    pub(crate) protocol_version: Option<u32>,
}

/// Parsed `--with-emitters` request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum WithEmitters {
    /// Discover and install all official `@faberlang/*` emitters from the catalog index.
    All,
    /// Install an explicit list of normalized scoped emitter specs.
    List(Vec<ScopedSpec>),
}

/// Outcome of syncing already-installed packages and installing `--with-emitters` packages after
/// `faber` activation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PostUpdateSyncOutcome {
    /// Compatibility surface resolved for the newly activated `faber` binary.
    pub(crate) compat: FaberCompatibility,
    /// Per-package sync and install verdicts.
    pub(crate) reports: Vec<PackageSyncReport>,
    /// Non-fatal warnings emitted on stderr (without the leading `warning: ` prefix).
    pub(crate) warnings: Vec<String>,
}

/// Comparison verdict for `faber update --edge --check`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EdgeCheckStatus {
    /// Running binary's embedded commit matches the latest edge build.
    UpToDate,
    /// Latest edge build differs from the running binary's commit (or build commit is absent).
    UpdateAvailable,
}

/// Whether `install_edge_release` downloaded a new binary, switched to a cached local edge binary,
/// or found `faber-edge` already pointing to the matching binary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EdgeInstallOutcome {
    /// Downloaded, verified, cached `faber-edge-<hash>`, and pointed `faber-edge` at it.
    Installed,
    /// Reused an already-cached `faber-edge-<hash>` binary and updated the `faber-edge` symlink.
    SwitchedLocal,
    /// `faber-edge` already resolved to a binary matching the remote `binarySha256`.
    AlreadyUpToDate,
}

/// Dispatch check/install policy, printing progress and errors. Check mode has its own 0/1/2
/// outcome contract; install failures exit with `UpdateError`'s class. Success returns normally.
/// Does not unwind on explicit process exit.
///
/// # Panics
///
/// Reporting macros can panic if stdout or stderr cannot be written.
pub(crate) fn cmd_update(args: &UpdateArgs) {
    if args.check {
        match args.rolling_channel() {
            Some(channel) => check_for_rolling_update(channel),
            None => check_for_update(),
        }
        return;
    }
    let result = match args.rolling_channel() {
        Some(channel) => run_update_rolling(args, channel),
        None => run_update(args),
    };
    if let Err(error) = result {
        eprintln!("error: {error}");
        std::process::exit(error.status);
    }
}

/// Run removal policy, printing errors and exiting with the returned failure class. Successful or
/// already-missing removals return normally; earlier removals are not rolled back.
///
/// # Panics
///
/// Reporting macros can panic if stdout or stderr cannot be written.
pub(crate) fn cmd_uninstall(args: &UninstallArgs) {
    if let Err(error) = run_uninstall(args) {
        eprintln!("error: {error}");
        std::process::exit(error.status);
    }
}

/// Format installed managed targets for `faber versions`: rolling channel slots (`edge`,
/// `danger-zone`, annotated with their cached symlink targets when symlinked), any additional
/// cached rolling builds, and descending semver releases, marking the active `faber` symlink
/// target with `*`.
pub(crate) fn format_versions_lines(bin_dir: &Path) -> Vec<String> {
    let active = active_version(bin_dir);
    let targets = installed_targets(bin_dir);
    let mut lines = Vec::new();
    for target in &targets {
        let name = target.file_name();
        match target {
            InstalledTarget::Rolling(channel) => {
                let mark = if active.as_deref() == Some(name.as_str()) {
                    "*"
                } else {
                    " "
                };
                match active_rolling_target(bin_dir, *channel).as_deref() {
                    Some(pointed) => lines.push(format!("{mark} {} -> {pointed}", channel.label())),
                    None => lines.push(format!("{mark} {}", channel.label())),
                }
            }
            InstalledTarget::RollingBuild(channel, _) => {
                let is_active_directly = active.as_deref() == Some(name.as_str());
                // Avoid repeating the build already shown on the `<channel> -> <file>` line unless
                // `faber` itself points directly at the cached binary.
                if !is_active_directly
                    && active_rolling_target(bin_dir, *channel).as_deref() == Some(name.as_str())
                {
                    continue;
                }
                let mark = if is_active_directly { "*" } else { " " };
                lines.push(format!("{mark} {name}"));
            }
            InstalledTarget::Release(_) => {
                let mark = if active.as_deref() == Some(name.as_str()) {
                    "*"
                } else {
                    " "
                };
                lines.push(format!("{mark} {}", target.display_name()));
            }
        }
    }
    lines
}

/// Print installed managed targets (`edge` first when present, then cached edge builds, then
/// descending semver versions) and mark a matching active symlink basename with `*`. Resolution
/// failure exits 1; unreadable inventories print as empty rather than failing. Does not read
/// release metadata or modify the install.
///
/// # Panics
///
/// Reporting macros can panic if stdout or stderr cannot be written.
pub(crate) fn cmd_versions(args: &VersionsArgs) {
    let bin_dir = match managed_bin_dir(args.prefix.as_deref()) {
        Ok(bin_dir) => bin_dir,
        Err(message) => {
            eprintln!("error: {message}");
            std::process::exit(1);
        }
    };
    let lines = format_versions_lines(&bin_dir);
    if lines.is_empty() {
        println!("no installed faber versions in {}", bin_dir.display());
        return;
    }
    for line in &lines {
        println!("{line}");
    }
    println!();
    println!("directory: {}", bin_dir.display());
}

/// Compare build-time semver with public release metadata independently of the install layout. A
/// newer release is outcome 1, a lookup/version error is 2, and equal/ahead returns normally.
fn check_for_update() {
    let current = match current_version() {
        Ok(current) => current,
        Err(message) => {
            eprintln!("error: {message}");
            std::process::exit(2);
        }
    };
    let release = match latest_release() {
        Ok(release) => release,
        Err(message) => {
            eprintln!("error: {message}");
            std::process::exit(2);
        }
    };
    println!("faber {}", super::version::runtime_display_version());
    println!(
        "latest public release: {} ({})",
        release.version, release.tag
    );
    match release.version.cmp(&current) {
        Ordering::Greater => {
            println!("  release: {}", release.url);
            println!("update available: faber update");
            std::process::exit(1);
        }
        Ordering::Equal => println!("up to date"),
        Ordering::Less => println!("ahead of the latest public release"),
    }
}

/// Compare the running binary's embedded build commit with the latest rolling build (`faber-edge`
/// or `faber-danger-zone`) for this platform independently of the install layout. A differing
/// commit (or missing build commit) is outcome 1, a lookup/metadata/host error is 2, and a
/// matching commit returns normally.
fn check_for_rolling_update(channel: RollingChannel) {
    let triple = match current_triple() {
        Ok(triple) => triple,
        Err(message) => {
            eprintln!("error: {message}");
            std::process::exit(2);
        }
    };
    let release = match latest_rolling_release(channel, DOWNLOAD_BASE, triple) {
        Ok(release) => release,
        Err(error) => {
            eprintln!("error: {error}");
            std::process::exit(2);
        }
    };
    let current_commit = current_build_commit();
    let status = match rolling_update_status(channel, current_commit.as_deref(), &release.commit) {
        Ok(status) => status,
        Err(message) => {
            eprintln!("error: {message}");
            std::process::exit(2);
        }
    };

    match current_commit.as_deref() {
        Some(commit) => println!(
            "faber {} ({})",
            super::version::runtime_display_version(),
            short_commit(commit)
        ),
        None => println!(
            "faber {} (unknown commit)",
            super::version::runtime_display_version()
        ),
    }
    println!(
        "latest {} build ({triple}): {}",
        channel.label(),
        format_edge_summary(&release)
    );
    match status {
        EdgeCheckStatus::UpToDate => println!("up to date"),
        EdgeCheckStatus::UpdateAvailable => {
            if !release.url.is_empty() {
                println!("  release: {}", release.url);
            }
            println!("update available: faber update {}", channel.flag());
            std::process::exit(1);
        }
    }
}

/// Format the indented `active:` status line for a semver release target, aligned with `bin:`/`download:`.
pub(crate) fn format_active_release_line(target_name: &str, already_active: bool) -> String {
    if already_active {
        format!("  active:   {target_name} (already active)")
    } else {
        format!("  active:   {target_name}")
    }
}

/// Format the indented `active:` status line for a rolling channel target, aligned with `bin:`/`download:`.
pub(crate) fn format_active_rolling_line(
    slot_name: &str,
    cached_name: &str,
    already_active: bool,
) -> String {
    if already_active {
        format!("  active:   {slot_name} -> {cached_name} (already active)")
    } else {
        format!("  active:   {slot_name} -> {cached_name}")
    }
}

/// Format an edge build's version, short commit, and build timestamp for status output.
fn format_edge_summary(edge: &EdgeRelease) -> String {
    match edge.built_at.as_deref() {
        Some(built_at) => {
            format!(
                "{} ({}, built {built_at})",
                edge.version,
                short_commit(&edge.commit)
            )
        }
        None => format!("{} ({})", edge.version, short_commit(&edge.commit)),
    }
}

/// Resolve the target and destination, stage only a missing versioned file, switch the active
/// link, and sync installed managed packages unless `--no-emitters` is set.
fn run_update(args: &UpdateArgs) -> Result<(), UpdateError> {
    let mut transport = LiveTransport::new();
    run_update_with(args, None, &mut transport).map(|_| ())
}

/// Testable core of `faber update` accepting an optional host-triple override and custom registry
/// transport for 100% offline mirror/mock verification.
pub(crate) fn run_update_with(
    args: &UpdateArgs,
    host_triple_override: Option<&str>,
    transport: &mut dyn RegistryTransport,
) -> Result<Option<PostUpdateSyncOutcome>, UpdateError> {
    let with_emitters = parse_optional_with_emitters(args.with_emitters.as_deref())?;
    let current = current_version()?;
    let target = match args.version.as_deref() {
        Some(raw) => parse_version(raw)?,
        None => latest_release()?.version,
    };
    let bin_dir = managed_bin_dir(args.prefix.as_deref())?;
    let triple = match host_triple_override {
        Some(triple) => triple,
        None => current_triple()?,
    };
    let base = args
        .base_url
        .as_deref()
        .unwrap_or(DOWNLOAD_BASE)
        .trim_end_matches('/');
    let target_name = release_binary_file_name(&target);
    let target_path = bin_dir.join(&target_name);
    let active = active_version(&bin_dir);

    println!("faber update — {current} -> {target} ({triple})");
    println!("  bin:      {}", bin_dir.display());

    // The staged binary and the active link have separate rename boundaries. Keeping the old
    // link until installation succeeds avoids activating a partial download; a later link
    // failure can still leave the new version installed but inactive.
    if target_path.is_file() {
        println!("  binary:   {} (already installed)", target_path.display());
    } else {
        let archive = format!("faber-v{target}-{triple}.tar.gz");
        println!("  download: {base}/faber-v{target}/{archive}");
        install_release(base, &target, triple, &bin_dir)?;
    }

    if active.as_deref() == Some(target_name.as_str()) {
        ensure_fsh_symlink(&bin_dir)?;
        println!("{}", format_active_release_line(&target_name, true));
    } else {
        point_symlink(&bin_dir, &target)?;
        println!("{}", format_active_release_line(&target_name, false));
    }

    if args.no_emitters {
        return Ok(None);
    }

    let ctx = PostSyncContext {
        prefix: args.prefix.as_deref(),
        bin_dir: &bin_dir,
        activated_binary: &target_path,
        target_version: &target,
        running_version: &current,
        is_edge: false,
        identity_schemas: None,
        triple,
        base_url: args.base_url.as_deref(),
        with_emitters: with_emitters.as_ref(),
    };
    let outcome = sync_packages_after_activation(&ctx, transport);
    print_sync_outcome(&outcome);
    Ok(Some(outcome))
}

/// Resolve the rolling build (`faber-edge` or `faber-danger-zone`) for this host, replace the
/// channel slot when changed, point `faber` at it, and sync installed managed packages unless
/// `--no-emitters` is set.
fn run_update_rolling(args: &UpdateArgs, channel: RollingChannel) -> Result<(), UpdateError> {
    parse_optional_with_emitters(args.with_emitters.as_deref())?;
    let triple = current_triple()?;
    let base = args
        .base_url
        .as_deref()
        .unwrap_or(DOWNLOAD_BASE)
        .trim_end_matches('/');
    let release = latest_rolling_release(channel, base, triple)?;
    let mut transport = LiveTransport::new();
    run_update_edge_with(args, &release, Some(triple), &mut transport).map(|_| ())
}

/// Testable core of `faber update --edge` and `faber update --danger-zone` given an
/// already-resolved [`EdgeRelease`].
pub(crate) fn run_update_edge_with(
    args: &UpdateArgs,
    edge: &EdgeRelease,
    host_triple_override: Option<&str>,
    transport: &mut dyn RegistryTransport,
) -> Result<Option<PostUpdateSyncOutcome>, UpdateError> {
    let channel = edge.channel;
    let slot_name = channel.slot_file_name();
    let with_emitters = parse_optional_with_emitters(args.with_emitters.as_deref())?;
    let current = current_version()?;
    let bin_dir = managed_bin_dir(args.prefix.as_deref())?;
    let triple = match host_triple_override {
        Some(triple) => triple,
        None => current_triple()?,
    };
    let base = args
        .base_url
        .as_deref()
        .unwrap_or(DOWNLOAD_BASE)
        .trim_end_matches('/');
    let cached_name = rolling_binary_file_name(channel, &edge.binary_sha256);
    let cached_path = bin_dir.join(&cached_name);
    let slot_link_path = bin_dir.join(&slot_name);
    let active = active_version(&bin_dir);

    let current_label = match current_build_commit() {
        Some(commit) => format!(
            "{} ({})",
            super::version::runtime_display_version(),
            short_commit(&commit)
        ),
        None => super::version::runtime_display_version(),
    };
    let remote_label = format!(
        "{} {} ({})",
        channel.label(),
        edge.version,
        short_commit(&edge.commit)
    );

    println!(
        "faber update {} — {current_label} -> {remote_label} ({triple})",
        channel.flag()
    );
    println!("  bin:      {}", bin_dir.display());
    if let Some(built_at) = edge.built_at.as_deref() {
        println!("  built:    {built_at}");
    }

    let will_download = !edge_binary_matches(&cached_path, &edge.binary_sha256)
        && !(is_regular_file_not_symlink(&slot_link_path)
            && edge_binary_matches(&slot_link_path, &edge.binary_sha256));
    if will_download {
        println!("  download: {base}/{}/{}", edge.tag, edge.archive_name);
    }
    let outcome = install_edge_release(base, edge, &bin_dir)?;
    let changed = match outcome {
        EdgeInstallOutcome::Installed => {
            println!("  binary:   {}", cached_path.display());
            true
        }
        EdgeInstallOutcome::SwitchedLocal => {
            println!("  binary:   {} (cached)", cached_path.display());
            true
        }
        EdgeInstallOutcome::AlreadyUpToDate => {
            println!("  binary:   {} (already up to date)", cached_path.display());
            false
        }
    };

    if active.as_deref() == Some(slot_name.as_str()) {
        ensure_fsh_symlink(&bin_dir)?;
        println!(
            "{}",
            format_active_rolling_line(&slot_name, &cached_name, !changed)
        );
    } else {
        point_symlink_name(&bin_dir, &slot_name)?;
        println!(
            "{}",
            format_active_rolling_line(&slot_name, &cached_name, false)
        );
    }

    if args.no_emitters {
        return Ok(None);
    }

    let identity_schemas = (!edge.schema_versions.is_empty())
        .then_some((&edge.schema_versions, edge.protocol_version));
    let ctx = PostSyncContext {
        prefix: args.prefix.as_deref(),
        bin_dir: &bin_dir,
        activated_binary: &cached_path,
        target_version: &edge.version,
        running_version: &current,
        is_edge: true,
        identity_schemas,
        triple,
        base_url: args.base_url.as_deref(),
        with_emitters: with_emitters.as_ref(),
    };
    let outcome = sync_packages_after_activation(&ctx, transport);
    print_sync_outcome(&outcome);
    Ok(Some(outcome))
}

/// Collect a rolling channel's slot link (`faber-edge` / `faber-danger-zone`, when present, or
/// when no cached builds exist / `faber` points at it) plus every cached hashed binary for that
/// channel in `bin_dir`.
fn collect_rolling_uninstall_targets(
    bin_dir: &Path,
    channel: RollingChannel,
    active: Option<&str>,
) -> Vec<InstalledTarget> {
    let slot_name = channel.slot_file_name();
    let builds = installed_rolling_builds(bin_dir, channel);
    let slot_exists = fs::symlink_metadata(bin_dir.join(&slot_name)).is_ok();
    let mut targets = Vec::with_capacity(builds.len() + 1);
    if slot_exists || builds.is_empty() || active == Some(slot_name.as_str()) {
        targets.push(InstalledTarget::Rolling(channel));
    }
    targets.extend(
        builds
            .into_iter()
            .map(|hash| InstalledTarget::RollingBuild(channel, hash)),
    );
    targets
}

/// Remove all, explicit, rolling-channel, or active managed binaries, reporting missing files
/// without failing.
///
/// `all` removes only a symlink at `bin/faber`; single-target removal unlinks `bin/faber` when its
/// previously read target basename matches. Removing a rolling channel (`--edge`, `--danger-zone`,
/// `--all`, or active rolling slot) removes both the channel symlink (or legacy regular file) and
/// all cached `faber-<channel>-<hash>` builds. No replacement version is activated. Inventory and
/// removal operate on filenames in `bin_dir`, not the active link's resolved destination: an
/// out-of-directory link target is never followed to delete its referent.
///
/// This prints progress and remaining versions. A missing/unreadable directory looks empty to
/// `installed_targets`; `all` can therefore have no targets to attempt removing.
///
/// # Errors
///
/// Resolution, selection, inspection, or removal failures return a generic `UpdateError` and can
/// leave partial changes; already missing binaries and links are not errors.
///
/// # Panics
///
/// Progress reporting can panic on a failed stdout write.
pub(crate) fn run_uninstall(args: &UninstallArgs) -> Result<(), UpdateError> {
    let bin_dir = managed_bin_dir(args.prefix.as_deref())?;
    let active = active_version(&bin_dir);
    let targets: Vec<InstalledTarget> = if args.all {
        let mut all = installed_targets(&bin_dir);
        for channel in RollingChannel::ALL {
            let slot = InstalledTarget::Rolling(channel);
            if !all.contains(&slot)
                && fs::symlink_metadata(bin_dir.join(channel.binary_name()))
                    .is_ok_and(|metadata| metadata.file_type().is_symlink())
            {
                all.insert(0, slot);
            }
        }
        all
    } else if let Some(channel) = args.rolling_channel() {
        collect_rolling_uninstall_targets(&bin_dir, channel, active.as_deref())
    } else if let Some(raw) = args.version.as_deref() {
        vec![InstalledTarget::Release(parse_version(raw)?)]
    } else {
        match active.as_deref().and_then(InstalledTarget::from_file_name) {
            Some(InstalledTarget::Rolling(channel)) => {
                collect_rolling_uninstall_targets(&bin_dir, channel, active.as_deref())
            }
            Some(target) => vec![target],
            None => {
                return Err(
                    "no active faber version to remove; pass --version <VERSION>, --edge, --danger-zone, or --all"
                        .to_owned()
                        .into(),
                );
            }
        }
    };

    let link = bin_dir.join("faber");
    let mut removed_link = false;
    for target in &targets {
        let name = target.file_name();
        let path = bin_dir.join(&name);
        match fs::remove_file(&path) {
            Ok(()) => println!("removed {}", path.display()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                println!("missing {}", path.display());
            }
            Err(err) => return Err(format!("cannot remove {}: {err}", path.display()).into()),
        }
        if let InstalledTarget::Rolling(channel) = target {
            drop(fs::remove_file(
                bin_dir.join(format!(".{}-active", channel.binary_name())),
            ));
        }
        if !args.all && active.as_deref() == Some(name.as_str()) && !removed_link {
            let marker = bin_dir.join(".faber-active");
            if marker.is_file() {
                drop(fs::remove_file(&marker));
            }
            match fs::remove_file(&link) {
                Ok(()) => {
                    println!("removed {}", link.display());
                    removed_link = true;
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(format!("cannot remove {}: {err}", link.display()).into()),
            }
        }
    }

    if args.all && !removed_link {
        let marker = bin_dir.join(".faber-active");
        if marker.is_file() {
            drop(fs::remove_file(&marker));
        }
        match fs::symlink_metadata(&link) {
            Ok(metadata) if metadata.file_type().is_symlink() => {
                fs::remove_file(&link)
                    .map_err(|err| format!("cannot remove {}: {err}", link.display()))?;
                println!("removed {}", link.display());
                removed_link = true;
            }
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(format!("cannot inspect {}: {err}", link.display()).into()),
        }
    }

    if args.all {
        let fsh_link = bin_dir.join("fsh");
        match fs::symlink_metadata(&fsh_link) {
            Ok(metadata) if metadata.file_type().is_symlink() => {
                fs::remove_file(&fsh_link)
                    .map_err(|err| format!("cannot remove {}: {err}", fsh_link.display()))?;
                println!("removed {}", fsh_link.display());
            }
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(format!("cannot inspect {}: {err}", fsh_link.display()).into()),
        }
    }

    if targets.is_empty() {
        println!("no installed faber versions in {}", bin_dir.display());
        return Ok(());
    }

    let remaining = installed_targets(&bin_dir);
    if remaining.is_empty() {
        println!("no installed faber versions remain");
    } else {
        let names: Vec<String> = remaining
            .iter()
            .filter_map(|target| match target {
                InstalledTarget::Rolling(channel) => {
                    Some(match active_rolling_target(&bin_dir, *channel).as_deref() {
                        Some(pointed) => format!("{} -> {pointed}", channel.label()),
                        None => channel.label().to_owned(),
                    })
                }
                InstalledTarget::RollingBuild(channel, _)
                    if active_rolling_target(&bin_dir, *channel).as_deref()
                        == Some(target.file_name().as_str()) =>
                {
                    None
                }
                InstalledTarget::RollingBuild(_, _) | InstalledTarget::Release(_) => {
                    Some(target.display_name())
                }
            })
            .collect();
        println!("remaining: {}", names.join(", "));
        if removed_link {
            println!(
                "no active version; point {} at one of the remaining versions",
                link.display()
            );
        }
    }
    Ok(())
}

/// Resolve the newest public `faber-v*` release. Other components' tags and prereleases are
/// ignored, and the winner is chosen by semver rather than list order.
///
/// Scans at most `MAX_RELEASE_PAGES` pages of 100 rows, stopping on an empty page. This is the
/// newest eligible release observed, not a guarantee over arbitrarily long repository history.
/// Performs no install writes.
///
/// # Errors
///
/// Returns a message for network/status/JSON errors or when no eligible row was observed.
pub(crate) fn latest_release() -> Result<PublicRelease, String> {
    let mut best = None;
    for page in 1..=MAX_RELEASE_PAGES {
        let url = format!("{RELEASES_API}?per_page=100&page={page}");
        let body = http_get(&url)?;
        let releases: Vec<ReleaseJson> = serde_json::from_slice(&body)
            .map_err(|err| format!("cannot parse the release list from {url}: {err}"))?;
        if releases.is_empty() {
            break;
        }
        for release in releases {
            consider_release(&mut best, &release);
        }
    }
    best.ok_or_else(|| format!("no public faber release found in {RELEASES_REPO}"))
}

/// Fold one release row into the current best stable `faber-v*` release without I/O. Drafts,
/// prerelease flags/suffixes, wrong prefixes, and malformed semver leave `best` unchanged. `None`
/// accepts the first eligible row; equal versions keep the earlier row and its URL.
pub(crate) fn consider_release(best: &mut Option<PublicRelease>, release: &ReleaseJson) {
    if release.draft || release.prerelease {
        return;
    }
    let Some(raw) = release.tag_name.strip_prefix(TAG_PREFIX) else {
        return;
    };
    let Ok(version) = Version::parse(raw) else {
        return;
    };
    // A semver prerelease (for example `faber-v2.0.0-rc.1`) is not a stable public release even
    // when GitHub's prerelease flag is unset.
    if !version.pre.is_empty() {
        return;
    }
    if best
        .as_ref()
        .is_none_or(|current| version > current.version)
    {
        *best = Some(PublicRelease {
            version,
            tag: release.tag_name.clone(),
            url: release.html_url.clone(),
        });
    }
}

/// Resolve the newest rolling build (`faber-edge` or `faber-danger-zone`) for `triple`, fetching
/// its release listing from GitHub and its optional metadata and identity receipts from `base`.
///
/// # Errors
///
/// Returns an `UpdateError` when the release API, asset selection, metadata download, or
/// provenance cross-check fails.
pub(crate) fn latest_rolling_release(
    channel: RollingChannel,
    base: &str,
    triple: &str,
) -> Result<EdgeRelease, UpdateError> {
    let api_url = channel.release_api_url();
    let body = http_get(api_url)?;
    let release: EdgeReleaseJson = serde_json::from_slice(&body).map_err(|err| {
        format!(
            "cannot parse the {} release from {api_url}: {err}",
            channel.label()
        )
    })?;
    let selection = select_rolling_assets(channel, &release, triple)?;
    let metadata = match selection.metadata_name.as_deref() {
        Some(name) => {
            let url = format!("{base}/{}/{name}", selection.tag);
            let raw = fetch_location(&url)?;
            let parsed: EdgeMetadataJson = serde_json::from_slice(&raw).map_err(|err| {
                format!(
                    "cannot parse {} metadata from {url}: {err}",
                    channel.label()
                )
            })?;
            Some(parsed)
        }
        None => None,
    };
    let identity_url = format!("{base}/{}/{}", selection.tag, selection.identity_name);
    let raw_identity = fetch_location(&identity_url)?;
    let identity: IdentityJson = serde_json::from_slice(&raw_identity)
        .map_err(|err| format!("cannot parse release identity from {identity_url}: {err}"))?;
    Ok(build_edge_release(selection, metadata, identity)?)
}

/// Select the newest archive and companion asset names for `triple` from a rolling channel release
/// payload (`faber-edge` or `faber-danger-zone`) without I/O.
///
/// If a version bump briefly leaves two archives for the same triple before cleanup removes the
/// older one, the archive with the highest semver wins.
///
/// # Errors
///
/// Refuses draft releases, missing platform archives, missing `.sha256` checksums, or missing
/// `.identity.json` provenance receipts.
pub(crate) fn select_rolling_assets(
    channel: RollingChannel,
    release: &EdgeReleaseJson,
    triple: &str,
) -> Result<EdgeAssetSelection, String> {
    let label = channel.label();
    let default_tag = channel.release_tag();
    if release.draft {
        return Err(format!(
            "{label} release {default_tag} in {RELEASES_REPO} is a draft"
        ));
    }
    let suffix = format!("-{triple}.tar.gz");
    let mut best: Option<(Version, String)> = None;
    for asset in &release.assets {
        let Some(rest) = asset.name.strip_prefix(TAG_PREFIX) else {
            continue;
        };
        let Some(raw_version) = rest.strip_suffix(&suffix) else {
            continue;
        };
        let Ok(version) = Version::parse(raw_version) else {
            continue;
        };
        if best.as_ref().is_none_or(|(current, _)| version > *current) {
            best = Some((version, asset.name.clone()));
        }
    }
    let (version, archive_name) = best.ok_or_else(|| {
        format!("no {label} archive for {triple} found in {RELEASES_REPO} ({default_tag})")
    })?;
    let checksum_name = format!("{archive_name}.sha256");
    if !release
        .assets
        .iter()
        .any(|asset| asset.name == checksum_name)
    {
        return Err(format!(
            "{label} release {default_tag} is missing checksum asset {checksum_name}"
        ));
    }
    let identity_name = format!("{TAG_PREFIX}{version}-{triple}.identity.json");
    if !release
        .assets
        .iter()
        .any(|asset| asset.name == identity_name)
    {
        return Err(format!(
            "{label} release {default_tag} is missing identity asset {identity_name}"
        ));
    }
    let expected_metadata = format!("{}{triple}.json", channel.metadata_prefix());
    let metadata_name = release
        .assets
        .iter()
        .any(|asset| asset.name == expected_metadata)
        .then_some(expected_metadata);
    let tag = if release.tag_name.is_empty() {
        default_tag.to_owned()
    } else {
        release.tag_name.clone()
    };
    Ok(EdgeAssetSelection {
        channel,
        version,
        tag,
        url: release.html_url.clone(),
        archive_name,
        checksum_name,
        identity_name,
        metadata_name,
    })
}

/// Select the newest archive and companion asset names for `triple` from a `faber-edge` release.
#[cfg(test)]
pub(crate) fn select_edge_assets(
    release: &EdgeReleaseJson,
    triple: &str,
) -> Result<EdgeAssetSelection, String> {
    select_rolling_assets(RollingChannel::Edge, release, triple)
}

/// Combine selected rolling asset names with parsed `<channel>-<triple>.json` and required
/// `identity.json` payloads, validating digest shapes and detecting mid-publish rotation
/// mismatches.
///
/// # Errors
///
/// Returns a message when required identity fields (`archive`, `sourceCommit`, `archiveSha256`,
/// `binarySha256`) are missing or malformed, or when identity and metadata disagree on commit or
/// archive name.
pub(crate) fn build_edge_release(
    selection: EdgeAssetSelection,
    metadata: Option<EdgeMetadataJson>,
    identity: IdentityJson,
) -> Result<EdgeRelease, String> {
    let channel = selection.channel;
    let label = channel.label();
    let tag = channel.release_tag();
    let flag = channel.flag();
    let meta_sha = metadata
        .as_ref()
        .map(|entry| entry.sha.trim())
        .filter(|value| !value.is_empty())
        .map(str::to_owned);
    let built_at = metadata
        .as_ref()
        .map(|entry| entry.built_at.trim())
        .filter(|value| !value.is_empty())
        .map(str::to_owned);

    let id_archive = identity.archive.trim();
    if id_archive.is_empty() {
        return Err(format!(
            "{label} release {tag} identity asset {} is missing archive",
            selection.identity_name
        ));
    }
    if id_archive != selection.archive_name {
        return Err(format!(
            "{label} release {tag} rotated during resolution: identity names {id_archive}, release lists {}; retry faber update {flag}",
            selection.archive_name
        ));
    }
    let commit = identity.source_commit.trim();
    if commit.is_empty() {
        return Err(format!(
            "{label} release {tag} identity asset {} is missing sourceCommit",
            selection.identity_name
        ));
    }
    let archive_sha256 =
        parse_hex_digest(identity.archive_sha256.trim(), "identity archiveSha256")?;
    let binary_sha256 = parse_hex_digest(identity.binary_sha256.trim(), "identity binarySha256")?;

    if let Some(meta) = meta_sha.as_deref()
        && meta != commit
    {
        return Err(format!(
            "{label} release {tag} rotated during resolution: {label} metadata has {}, identity has {}; retry faber update {flag}",
            short_commit(meta),
            short_commit(commit)
        ));
    }

    Ok(EdgeRelease {
        channel,
        version: selection.version,
        tag: selection.tag,
        url: selection.url,
        archive_name: selection.archive_name,
        checksum_name: selection.checksum_name,
        commit: commit.to_owned(),
        built_at,
        archive_sha256,
        binary_sha256,
        schema_versions: identity.schema_versions,
        protocol_version: identity.protocol_version,
    })
}

/// Compare the running binary's embedded build commit with the resolved rolling release's commit.
///
/// # Errors
///
/// Returns a message when `remote_commit` is empty.
pub(crate) fn rolling_update_status(
    channel: RollingChannel,
    current_commit: Option<&str>,
    remote_commit: &str,
) -> Result<EdgeCheckStatus, String> {
    let remote = remote_commit.trim();
    if remote.is_empty() {
        return Err(format!(
            "{} release {} metadata does not include a source commit",
            channel.label(),
            channel.release_tag()
        ));
    }
    let current = current_commit
        .map(str::trim)
        .filter(|value| !value.is_empty());
    if current == Some(remote) {
        Ok(EdgeCheckStatus::UpToDate)
    } else {
        Ok(EdgeCheckStatus::UpdateAvailable)
    }
}

/// Compare the running binary's embedded build commit with a resolved `faber-edge` commit.
#[cfg(test)]
pub(crate) fn edge_update_status(
    current_commit: Option<&str>,
    remote_commit: &str,
) -> Result<EdgeCheckStatus, String> {
    rolling_update_status(RollingChannel::Edge, current_commit, remote_commit)
}

/// Build the shared GitHub request headers used by updater HTTP fetches.
fn github_request_headers() -> Vec<(String, String)> {
    let mut headers = vec![
        (
            "User-Agent".to_owned(),
            concat!("faber/", env!("CARGO_PKG_VERSION")).to_owned(),
        ),
        (
            "Accept".to_owned(),
            "application/vnd.github+json".to_owned(),
        ),
    ];
    if let Some(token) = github_token() {
        headers.push(("Authorization".to_owned(), format!("Bearer {token}")));
    }
    headers
}

/// Check HTTP status of a fetched updater response, formatting rate-limit guidance on 403/429.
fn check_http_response(url: &str, response: faber_leaf::http::Fetched) -> Result<Vec<u8>, String> {
    let status = usize::from(response.status);
    if (200..300).contains(&status) {
        return Ok(response.body);
    }
    let detail = String::from_utf8_lossy(&response.body);
    if response.status == 403 || response.status == 429 {
        Err(format!(
            "GitHub rate limit or authorization failure ({}) for {url}; \
             set GITHUB_TOKEN or GH_TOKEN and retry. {detail}",
            response.status
        ))
    } else {
        Err(format!(
            "GET {url} failed with HTTP {}: {detail}",
            response.status
        ))
    }
}

/// Fetch a bounded body with GitHub request headers and the first nonempty token, when present.
/// Non-2xx responses are errors; 403/429 add token/rate-limit guidance. The same headers, including
/// authorization, are used for arbitrary caller-supplied initial asset hosts, not just the public
/// API. The HTTP client handles bounded redirects and drops authorization on authority changes;
/// this helper itself neither restricts hosts nor requires HTTPS.
fn http_get(url: &str) -> Result<Vec<u8>, String> {
    let headers = github_request_headers();
    let response = faber_leaf::http::fetch(url, &headers, MAX_DOWNLOAD_BYTES)
        .map_err(|err| format!("cannot reach {url}: {err}"))?;
    check_http_response(url, response)
}

/// Like [`http_get`], rendering a live `  progress:` bar on interactive terminals during download.
fn http_get_with_progress(url: &str) -> Result<Vec<u8>, String> {
    let headers = github_request_headers();
    let mut progress = super::update_progress::DownloadProgress::stdout();
    progress.start_connecting();
    let response = faber_leaf::http::fetch_with_progress(
        url,
        &headers,
        MAX_DOWNLOAD_BYTES,
        &mut |received, total| progress.update(received, total),
    )
    .map_err(|err| format!("cannot reach {url}: {err}"))?;
    let body = check_http_response(url, response)?;
    progress.finish(u64::try_from(body.len()).unwrap_or(u64::MAX));
    Ok(body)
}

/// Prefer nonempty `GITHUB_TOKEN` over `GH_TOKEN`; absent/non-Unicode values are ignored.
fn github_token() -> Option<String> {
    ["GITHUB_TOKEN", "GH_TOKEN"]
        .iter()
        .find_map(|name| std::env::var(name).ok().filter(|value| !value.is_empty()))
}

/// Read a release asset from an HTTP(S) URL or a local directory path. Local paths keep the updater
/// and its tests usable against a mirror or fixture.
///
/// Any `://` substring selects the HTTP helper; this does not decode `file://` URLs. HTTP bodies
/// use the shared size bound, while local files are read in full. No install files are modified.
///
/// # Errors
///
/// HTTP failures return a generic update error; local read failures carry `NO_INPUT`.
pub(crate) fn fetch_location(location: &str) -> Result<Vec<u8>, UpdateError> {
    if location.contains("://") {
        return Ok(http_get(location)?);
    }
    fs::read(location).map_err(|err| UpdateError {
        status: faber_cli::exit_status::NO_INPUT,
        message: format!("cannot read {location}: {err}"),
    })
}

/// Like [`fetch_location`], showing a terminal progress bar for HTTP(S) archive downloads.
fn fetch_location_with_progress(location: &str) -> Result<Vec<u8>, UpdateError> {
    if location.contains("://") {
        return Ok(http_get_with_progress(location)?);
    }
    fs::read(location).map_err(|err| UpdateError {
        status: faber_cli::exit_status::NO_INPUT,
        message: format!("cannot read {location}: {err}"),
    })
}

/// Download, verify, and stage one release binary inside `bin_dir`. Nothing is written beside the
/// target until the checksum matches.
///
/// `base` must already have trailing slashes removed; asset paths append `faber-v<version>` and the
/// version/triple archive name. Validates the checksum token before creating `bin_dir`, writes a
/// fixed sibling staging path, then renames it to `faber-<version>`. Does not switch the symlink,
/// verify executable contents, or lock concurrent installs. Rename failure cleans up staging on a
/// best-effort basis; extraction failure can leave a partial staging file. The CLI supplies
/// `triple` from `current_triple`; other callers must supply a trusted release filename component.
/// This function does not validate platform compatibility or require that `version` be newer
/// than the running executable.
///
/// # Errors
///
/// Download, checksum, archive, and filesystem errors return `UpdateError`; destination writes
/// use `CANT_CREATE`, local asset reads use `NO_INPUT`, and other failures are generic.
pub(crate) fn install_release(
    base: &str,
    version: &Version,
    triple: &str,
    bin_dir: &Path,
) -> Result<(), UpdateError> {
    let archive_name = format!("faber-v{version}-{triple}.tar.gz");
    let archive_url = format!("{base}/faber-v{version}/{archive_name}");
    let checksum_url = format!("{archive_url}.sha256");
    let archive = fetch_location_with_progress(&archive_url)?;
    let checksum = fetch_location(&checksum_url)?;
    let expected = parse_checksum(&checksum)?;
    // Check the compressed bytes before creating directories or touching staging. The checksum
    // comes from the same base as the archive: it detects inconsistency, not a malicious mirror.
    let actual = sha256_hex(&archive);
    if actual != expected {
        return Err(format!(
            "checksum mismatch for {archive_url}\n  expected: {expected}\n  actual:   {actual}\n  the downloaded archive was not installed"
        )
        .into());
    }

    fs::create_dir_all(bin_dir).map_err(|err| {
        UpdateError::cant_create(format!("cannot create {}: {err}", bin_dir.display()))
    })?;
    let staged = bin_dir.join(format!(".faber-{version}.tmp"));
    fs::remove_file(&staged).ok();
    extract_bin(&archive, &staged)?;
    let target = bin_dir.join(release_binary_file_name(version));
    if let Err(err) = fs::rename(&staged, &target) {
        fs::remove_file(&staged).ok();
        return Err(UpdateError::cant_create(format!(
            "cannot install {}: {err}",
            target.display()
        )));
    }
    Ok(())
}

/// Download, verify, and cache one rolling binary as `faber-<channel>-<sha256-12>` inside
/// `bin_dir`, then atomically point the relative `faber-<channel>` symlink at it.
///
/// Earlier `faber-<channel>-<sha256-12>` binaries remain untouched on disk so callers can flip the
/// channel symlink back to a previous local download if a newer rolling build breaks.
///
/// - Returns [`EdgeInstallOutcome::AlreadyUpToDate`] when the channel slot already points to a
///   cached binary matching `edge.binary_sha256` (or when a legacy regular file matches and is
///   migrated in place without downloading).
/// - Returns [`EdgeInstallOutcome::SwitchedLocal`] when the cached binary is already present and
///   matches `edge.binary_sha256`, updating the channel symlink without re-downloading.
/// - Otherwise downloads, verifies the archive checksum, provenance `archiveSha256`, and extracted
///   `binarySha256`, preserves any legacy regular channel file under its own hash, and atomically
///   updates the channel symlink. Does not switch the `faber` symlink.
///
/// # Errors
///
/// Download, checksum, rotation-mismatch, archive, and filesystem errors return `UpdateError`;
/// destination writes use `CANT_CREATE`, local asset reads use `NO_INPUT`, and other failures are
/// generic.
pub(crate) fn install_edge_release(
    base: &str,
    edge: &EdgeRelease,
    bin_dir: &Path,
) -> Result<EdgeInstallOutcome, UpdateError> {
    let channel = edge.channel;
    let cached_name = rolling_binary_file_name(channel, &edge.binary_sha256);
    let cached_path = bin_dir.join(&cached_name);
    let slot_link = bin_dir.join(channel.slot_file_name());

    if active_rolling_target(bin_dir, channel).as_deref() == Some(cached_name.as_str())
        && edge_binary_matches(&cached_path, &edge.binary_sha256)
    {
        return Ok(EdgeInstallOutcome::AlreadyUpToDate);
    }

    if edge_binary_matches(&cached_path, &edge.binary_sha256) {
        migrate_legacy_rolling_file(bin_dir, channel, &slot_link, &cached_name)?;
        point_rolling_symlink(bin_dir, channel, &cached_name)?;
        return Ok(EdgeInstallOutcome::SwitchedLocal);
    }

    if is_regular_file_not_symlink(&slot_link)
        && edge_binary_matches(&slot_link, &edge.binary_sha256)
    {
        copy_or_link_staged(&slot_link, bin_dir, &cached_name)?;
        point_rolling_symlink(bin_dir, channel, &cached_name)?;
        return Ok(EdgeInstallOutcome::AlreadyUpToDate);
    }

    let archive_url = format!("{base}/{}/{}", edge.tag, edge.archive_name);
    let checksum_url = format!("{base}/{}/{}", edge.tag, edge.checksum_name);
    let archive = fetch_location_with_progress(&archive_url)?;
    let checksum = fetch_location(&checksum_url)?;
    let expected = parse_checksum(&checksum)?;
    let actual = sha256_hex(&archive);
    if actual != expected {
        return Err(format!(
            "checksum mismatch for {archive_url}\n  expected: {expected}\n  actual:   {actual}\n  the downloaded archive was not installed"
        )
        .into());
    }
    if actual != edge.archive_sha256 {
        return Err(format!(
            "{} release {} rotated during download for {archive_url}\n  identity: {}\n  actual:   {actual}\n  retry faber update {}",
            channel.label(),
            edge.tag,
            edge.archive_sha256,
            channel.flag()
        )
        .into());
    }

    fs::create_dir_all(bin_dir).map_err(|err| {
        UpdateError::cant_create(format!("cannot create {}: {err}", bin_dir.display()))
    })?;
    let staged = bin_dir.join(format!(".{cached_name}.tmp"));
    fs::remove_file(&staged).ok();
    let actual_binary = extract_bin_with_digest(&archive, &staged)?;
    if actual_binary != edge.binary_sha256 {
        fs::remove_file(&staged).ok();
        return Err(format!(
            "extracted binary digest mismatch for {archive_url}\n  expected: {}\n  actual:   {actual_binary}\n  the downloaded archive was not installed",
            edge.binary_sha256
        )
        .into());
    }
    if let Err(err) = fs::rename(&staged, &cached_path) {
        fs::remove_file(&staged).ok();
        return Err(UpdateError::cant_create(format!(
            "cannot install {}: {err}",
            cached_path.display()
        )));
    }
    migrate_legacy_rolling_file(bin_dir, channel, &slot_link, &cached_name)?;
    point_rolling_symlink(bin_dir, channel, &cached_name)?;
    Ok(EdgeInstallOutcome::Installed)
}

/// Return whether `path` is a regular file on disk and not a symlink.
fn is_regular_file_not_symlink(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_file())
}

/// If `slot_link` is a legacy regular file (from installs before hashed caching), preserve a
/// hashed copy at `faber-<channel>-<sha256-12>` before replacing the slot with a symlink.
fn migrate_legacy_rolling_file(
    bin_dir: &Path,
    channel: RollingChannel,
    slot_link: &Path,
    new_cached_name: &str,
) -> Result<(), UpdateError> {
    if !is_regular_file_not_symlink(slot_link) {
        return Ok(());
    }
    let old_sha = sha256_file_hex(slot_link).map_err(|err| {
        format!(
            "cannot hash legacy {} binary {}: {err}",
            channel.label(),
            slot_link.display()
        )
    })?;
    let old_cached_name = rolling_binary_file_name(channel, &old_sha);
    if old_cached_name == new_cached_name || bin_dir.join(&old_cached_name).is_file() {
        return Ok(());
    }
    copy_or_link_staged(slot_link, bin_dir, &old_cached_name)
}

/// Atomically place a copy (preferring a zero-copy hard link) of `src` at `bin_dir/<dest_name>`.
fn copy_or_link_staged(src: &Path, bin_dir: &Path, dest_name: &str) -> Result<(), UpdateError> {
    let staged = bin_dir.join(format!(".{dest_name}.tmp"));
    let dest = bin_dir.join(dest_name);
    fs::remove_file(&staged).ok();
    if fs::hard_link(src, &staged).is_err() {
        fs::copy(src, &staged).map_err(|err| {
            UpdateError::cant_create(format!(
                "cannot preserve legacy edge binary {}: {err}",
                dest.display()
            ))
        })?;
        set_executable(&staged)?;
    }
    if let Err(err) = fs::rename(&staged, &dest) {
        fs::remove_file(&staged).ok();
        return Err(UpdateError::cant_create(format!(
            "cannot install {}: {err}",
            dest.display()
        )));
    }
    Ok(())
}

/// Return whether `path` is an existing file whose SHA-256 equals `expected_binary_sha256`.
fn edge_binary_matches(path: &Path, expected_binary_sha256: &str) -> bool {
    if !path.is_file() {
        return false;
    }
    sha256_file_hex(path).is_ok_and(|actual| actual == expected_binary_sha256)
}

/// Stream a file in 64 KiB chunks into a lowercase SHA-256 hex digest.
fn sha256_file_hex(path: &Path) -> std::io::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0_u8; 64 * 1024];
    loop {
        let count = file.read(&mut buf)?;
        if count == 0 {
            break;
        }
        hasher.update(&buf[..count]);
    }
    Ok(hasher.finalize_hex())
}

/// Copy the first matching `bin/faber` member of a gzip tar archive if it is a regular file.
///
/// Also accepts a `./` prefix, ignores unrelated members, and never unpacks their paths. Does not
/// verify a checksum itself; the caller must do so before invoking it for an install. `dest` is
/// created/truncated and made mode 0755 on Unix. A failed copy can leave partial destination data;
/// duplicate matching members and decompressed size are not validated.
///
/// # Errors
///
/// Missing/non-regular members, malformed archives, and permission/metadata failures return an
/// `UpdateError`. File creation, copying, and executable-permission writes carry `CANT_CREATE`,
/// including a copy error caused by reading the archive. Errors before copying and metadata-read
/// failures are generic.
pub(crate) fn extract_bin(archive: &[u8], dest: &Path) -> Result<(), UpdateError> {
    extract_bin_with_digest(archive, dest).map(|_| ())
}

/// Extract `bin/faber` (or `bin/faber.exe`) to `dest` from either a `.tar.gz` or `.zip` release
/// archive, returning the extracted file's lowercase SHA-256 digest.
fn extract_bin_with_digest(archive: &[u8], dest: &Path) -> Result<String, UpdateError> {
    if archive.starts_with(b"PK\x03\x04") {
        return extract_zip_bin_with_digest(archive, dest);
    }
    let decoder = flate2::read::GzDecoder::new(std::io::Cursor::new(archive));
    let mut tar = tar::Archive::new(decoder);
    let entries = tar
        .entries()
        .map_err(|err| format!("cannot read the release archive: {err}"))?;
    for entry in entries {
        let mut entry = entry.map_err(|err| format!("cannot read the release archive: {err}"))?;
        let path = entry
            .path()
            .map_err(|err| format!("bad path in the release archive: {err}"))?
            .into_owned();
        let path = path.strip_prefix("./").unwrap_or(&path);
        // Never join an archive path onto the destination directory. Only this exact regular
        // member contributes bytes, so unrelated names and links cannot choose install paths.
        if path != Path::new("bin/faber") && path != Path::new("bin/faber.exe") {
            continue;
        }
        if !entry.header().entry_type().is_file() {
            return Err("the release archive's bin/faber is not a regular file"
                .to_owned()
                .into());
        }
        let mut file = fs::File::create(dest).map_err(|err| {
            UpdateError::cant_create(format!("cannot create {}: {err}", dest.display()))
        })?;
        let mut hasher = Sha256::new();
        let mut buf = [0_u8; 64 * 1024];
        loop {
            let count = entry.read(&mut buf).map_err(|err| {
                UpdateError::cant_create(format!("cannot extract bin/faber: {err}"))
            })?;
            if count == 0 {
                break;
            }
            hasher.update(&buf[..count]);
            file.write_all(&buf[..count]).map_err(|err| {
                UpdateError::cant_create(format!("cannot extract bin/faber: {err}"))
            })?;
        }
        set_executable(dest)?;
        return Ok(hasher.finalize_hex());
    }
    Err("the release archive does not contain bin/faber"
        .to_owned()
        .into())
}

/// Extract `bin/faber.exe` (or `bin/faber`) from a `.zip` release archive, returning its SHA-256.
fn extract_zip_bin_with_digest(archive: &[u8], dest: &Path) -> Result<String, UpdateError> {
    let mut zip = zip::ZipArchive::new(std::io::Cursor::new(archive))
        .map_err(|err| format!("cannot read the release zip archive: {err}"))?;
    for index in 0..zip.len() {
        let mut entry = zip
            .by_index(index)
            .map_err(|err| format!("cannot read the release zip archive: {err}"))?;
        let normalized = entry.name().strip_prefix("./").unwrap_or(entry.name());
        if normalized != "bin/faber.exe" && normalized != "bin/faber" {
            continue;
        }
        if !entry.is_file() {
            return Err("the release archive's bin/faber is not a regular file"
                .to_owned()
                .into());
        }
        let mut file = fs::File::create(dest).map_err(|err| {
            UpdateError::cant_create(format!("cannot create {}: {err}", dest.display()))
        })?;
        let mut hasher = Sha256::new();
        let mut buf = [0_u8; 64 * 1024];
        loop {
            let count = entry.read(&mut buf).map_err(|err| {
                UpdateError::cant_create(format!("cannot extract bin/faber: {err}"))
            })?;
            if count == 0 {
                break;
            }
            hasher.update(&buf[..count]);
            file.write_all(&buf[..count]).map_err(|err| {
                UpdateError::cant_create(format!("cannot extract bin/faber: {err}"))
            })?;
        }
        set_executable(dest)?;
        return Ok(hasher.finalize_hex());
    }
    Err("the release archive does not contain bin/faber"
        .to_owned()
        .into())
}

/// Set the extracted regular file's Unix mode to 0755; metadata/write errors are returned.
#[cfg(unix)]
fn set_executable(path: &Path) -> Result<(), UpdateError> {
    use std::os::unix::fs::PermissionsExt;
    let mut permissions = fs::metadata(path)
        .map_err(|err| format!("cannot read {}: {err}", path.display()))?
        .permissions();
    permissions.set_mode(0o755);
    fs::set_permissions(path, permissions).map_err(|err| {
        UpdateError::cant_create(format!("cannot make {} executable: {err}", path.display()))
    })
}

/// Non-Unix extraction has no executable-bit step; activation is rejected separately.
#[cfg(not(unix))]
fn set_executable(_path: &Path) -> Result<(), UpdateError> {
    Ok(())
}

/// Point `<bin_dir>/faber` at `faber-<version>` with an atomic rename of a freshly created symlink.
/// The target is relative so the prefix can move.
///
/// Assumes `bin_dir` exists and does not verify the target file. Uses a fixed staging name, so
/// this atomic replacement does not serialize simultaneous updater invocations.
///
/// # Errors
///
/// Creation/rename errors carry `CANT_CREATE`; rename failure removes the staged link best-effort.
#[cfg(unix)]
pub(crate) fn point_symlink(bin_dir: &Path, version: &Version) -> Result<(), UpdateError> {
    point_symlink_name(bin_dir, &release_binary_file_name(version))
}

/// Point `<bin_dir>/faber` at a sibling filename (`faber-<version>` or `faber-edge`) with an
/// atomic rename of a freshly created relative symlink, and keep `<bin_dir>/fsh -> faber` in sync.
///
/// # Errors
///
/// Creation/rename errors carry `CANT_CREATE`; rename failure removes the staged link best-effort.
#[cfg(unix)]
pub(crate) fn point_symlink_name(bin_dir: &Path, target_name: &str) -> Result<(), UpdateError> {
    let link = bin_dir.join("faber");
    let staged = bin_dir.join(".faber.link.tmp");
    fs::remove_file(&staged).ok();
    std::os::unix::fs::symlink(target_name, &staged).map_err(|err| {
        UpdateError::cant_create(format!("cannot create the faber symlink: {err}"))
    })?;
    if let Err(err) = fs::rename(&staged, &link) {
        fs::remove_file(&staged).ok();
        return Err(UpdateError::cant_create(format!(
            "cannot point {} at {target_name}: {err}",
            link.display()
        )));
    }
    ensure_fsh_symlink(bin_dir)?;
    Ok(())
}

/// Ensure `<bin_dir>/fsh` points at `faber` with a relative symlink so switching `faber` switches
/// `fsh` in lockstep. Leaves an unrelated non-symlink file named `fsh` untouched.
#[cfg(unix)]
pub(crate) fn ensure_fsh_symlink(bin_dir: &Path) -> Result<(), UpdateError> {
    let link = bin_dir.join("fsh");
    match fs::symlink_metadata(&link) {
        Ok(metadata) if !metadata.file_type().is_symlink() => return Ok(()),
        Ok(_) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(UpdateError::cant_create(format!(
                "cannot inspect {}: {err}",
                link.display()
            )));
        }
    }
    let staged = bin_dir.join(".fsh.link.tmp");
    fs::remove_file(&staged).ok();
    std::os::unix::fs::symlink("faber", &staged)
        .map_err(|err| UpdateError::cant_create(format!("cannot create the fsh symlink: {err}")))?;
    if let Err(err) = fs::rename(&staged, &link) {
        fs::remove_file(&staged).ok();
        return Err(UpdateError::cant_create(format!(
            "cannot point {} at faber: {err}",
            link.display()
        )));
    }
    Ok(())
}

#[cfg(windows)]
fn replace_windows_exe(source: &Path, dest: &Path) -> Result<(), UpdateError> {
    let staged = dest.with_extension("exe.tmp");
    let backup = dest.with_extension("exe.old");
    drop(fs::remove_file(&staged));
    drop(fs::remove_file(&backup));
    if fs::hard_link(source, &staged).is_err() {
        fs::copy(source, &staged).map_err(|err| {
            UpdateError::cant_create(format!(
                "cannot stage {} from {}: {err}",
                dest.display(),
                source.display()
            ))
        })?;
    }
    if dest.exists() {
        // Windows permits renaming a running `.exe`, even when deletion/overwrite is locked.
        drop(fs::rename(dest, &backup));
    }
    if let Err(err) = fs::rename(&staged, dest) {
        drop(fs::remove_file(&staged));
        return Err(UpdateError::cant_create(format!(
            "cannot activate {}: {err}",
            dest.display()
        )));
    }
    drop(fs::remove_file(&backup));
    Ok(())
}

#[cfg(windows)]
pub(crate) fn ensure_fsh_symlink(bin_dir: &Path) -> Result<(), UpdateError> {
    let faber = bin_dir.join("faber.exe");
    if !faber.is_file() {
        return Ok(());
    }
    replace_windows_exe(&faber, &bin_dir.join("fsh.exe"))
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn ensure_fsh_symlink(_bin_dir: &Path) -> Result<(), UpdateError> {
    Ok(())
}

/// Activate `faber-<version>` on Windows by placing `faber.exe` / `fsh.exe` and recording the
/// active target in `.faber-active` (no Developer Mode symlink privilege required).
#[cfg(windows)]
pub(crate) fn point_symlink(bin_dir: &Path, version: &Version) -> Result<(), UpdateError> {
    point_symlink_name(bin_dir, &release_binary_file_name(version))
}

#[cfg(windows)]
pub(crate) fn point_symlink_name(bin_dir: &Path, target_name: &str) -> Result<(), UpdateError> {
    let source = bin_dir.join(target_name);
    replace_windows_exe(&source, &bin_dir.join("faber.exe"))?;
    fs::write(bin_dir.join(".faber-active"), format!("{target_name}\n")).map_err(|err| {
        UpdateError::cant_create(format!("cannot record active faber version: {err}"))
    })?;
    ensure_fsh_symlink(bin_dir)?;
    Ok(())
}

/// Refuse activation on non-Unix, non-Windows platforms rather than installing a different layout.
#[cfg(not(any(unix, windows)))]
pub(crate) fn point_symlink(bin_dir: &Path, version: &Version) -> Result<(), UpdateError> {
    point_symlink_name(bin_dir, &release_binary_file_name(version))
}

/// Refuse activation on non-Unix, non-Windows platforms rather than installing a different layout.
#[cfg(not(any(unix, windows)))]
pub(crate) fn point_symlink_name(_bin_dir: &Path, _target_name: &str) -> Result<(), UpdateError> {
    Err("faber updates require a Unix or Windows filesystem"
        .to_owned()
        .into())
}

/// Point `<bin_dir>/faber-<channel>` at a cached sibling `faber-<channel>-<hash>` binary with an
/// atomic rename of a freshly created relative symlink.
///
/// # Errors
///
/// Creation/rename errors carry `CANT_CREATE`; rename failure removes the staged link best-effort.
#[cfg(unix)]
pub(crate) fn point_rolling_symlink(
    bin_dir: &Path,
    channel: RollingChannel,
    target_name: &str,
) -> Result<(), UpdateError> {
    let slot_name = channel.binary_name();
    let link = bin_dir.join(slot_name);
    let staged = bin_dir.join(channel.staged_link_name());
    fs::remove_file(&staged).ok();
    std::os::unix::fs::symlink(target_name, &staged).map_err(|err| {
        UpdateError::cant_create(format!("cannot create the {slot_name} symlink: {err}"))
    })?;
    if let Err(err) = fs::rename(&staged, &link) {
        fs::remove_file(&staged).ok();
        return Err(UpdateError::cant_create(format!(
            "cannot point {} at {target_name}: {err}",
            link.display()
        )));
    }
    Ok(())
}

#[cfg(windows)]
pub(crate) fn point_rolling_symlink(
    bin_dir: &Path,
    channel: RollingChannel,
    target_name: &str,
) -> Result<(), UpdateError> {
    let slot_name = channel.binary_name();
    let source = bin_dir.join(target_name);
    replace_windows_exe(&source, &bin_dir.join(channel.slot_file_name()))?;
    fs::write(
        bin_dir.join(format!(".{slot_name}-active")),
        format!("{target_name}\n"),
    )
    .map_err(|err| {
        UpdateError::cant_create(format!("cannot record active {slot_name} target: {err}"))
    })?;
    Ok(())
}

/// Refuse rolling channel symlink updates on unsupported platforms.
#[cfg(not(any(unix, windows)))]
pub(crate) fn point_rolling_symlink(
    _bin_dir: &Path,
    _channel: RollingChannel,
    _target_name: &str,
) -> Result<(), UpdateError> {
    Err("faber updates require a Unix or Windows filesystem"
        .to_owned()
        .into())
}

/// Point `<bin_dir>/faber-edge` at a cached sibling `faber-edge-<hash>` binary.
#[cfg(test)]
pub(crate) fn point_edge_symlink(bin_dir: &Path, target_name: &str) -> Result<(), UpdateError> {
    point_rolling_symlink(bin_dir, RollingChannel::Edge, target_name)
}

/// Return the active link target's UTF-8 basename without validating semver or target existence.
/// `None` covers non-symlinks, read errors, missing basenames, and non-UTF-8 names. Absolute or
/// out-of-directory targets are accepted; only the basename is returned to inventory/removal code.
pub(crate) fn active_version(bin_dir: &Path) -> Option<String> {
    if let Some(target) = fs::read_link(bin_dir.join("faber"))
        .ok()
        .and_then(|target| target.file_name()?.to_str().map(str::to_owned))
    {
        return Some(target);
    }
    read_active_marker(&bin_dir.join(".faber-active"))
}

/// Return the target basename of `<bin_dir>/faber-<channel>` when it is a symlink or has a
/// Windows active-target marker.
pub(crate) fn active_rolling_target(bin_dir: &Path, channel: RollingChannel) -> Option<String> {
    let slot = channel.binary_name();
    if let Some(target) = fs::read_link(bin_dir.join(slot))
        .ok()
        .and_then(|target| target.file_name()?.to_str().map(str::to_owned))
    {
        return Some(target);
    }
    read_active_marker(&bin_dir.join(format!(".{slot}-active")))
}

/// Read a single-line active-target marker file written on Windows installs.
fn read_active_marker(path: &Path) -> Option<String> {
    let raw = fs::read_to_string(path).ok()?;
    let trimmed = raw.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

/// Return the target basename of `<bin_dir>/faber-edge` when it is a symlink.
#[cfg(test)]
pub(crate) fn active_edge_target(bin_dir: &Path) -> Option<String> {
    active_rolling_target(bin_dir, RollingChannel::Edge)
}

/// List cached `faber-<channel>-<sha256-12>` hashes whose paths resolve to files, sorted ascending.
///
/// An unreadable/missing directory yields an empty list; unrelated names and non-files are skipped.
pub(crate) fn installed_rolling_builds(bin_dir: &Path, channel: RollingChannel) -> Vec<String> {
    let mut hashes = Vec::new();
    let Ok(entries) = fs::read_dir(bin_dir) else {
        return hashes;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        let Some(hash) = parse_rolling_cached_hash(channel, name) else {
            continue;
        };
        if entry.path().is_file() {
            hashes.push(hash.to_owned());
        }
    }
    hashes.sort();
    hashes
}

/// List `faber-<semver>` entries whose paths resolve to files, sorted newest first. Does not
/// inspect executable contents or mode, and follows symlinks for the file check. Inventory
/// accepts semver prerelease/build suffixes too; stable-release filtering applies only to remote
/// discovery, not to filenames in an existing install.
///
/// An unreadable/missing directory yields an empty list; bad names and failed entries are skipped.
pub(crate) fn installed_versions(bin_dir: &Path) -> Vec<Version> {
    let mut versions = Vec::new();
    let Ok(entries) = fs::read_dir(bin_dir) else {
        return versions;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        let Some(raw) = strip_exe_suffix(name).strip_prefix("faber-") else {
            continue;
        };
        let Ok(version) = Version::parse(raw) else {
            continue;
        };
        if entry.path().is_file() {
            versions.push(version);
        }
    }
    versions.sort();
    versions.reverse();
    versions
}

/// List all recognized managed binaries: rolling channels (`edge`, `danger-zone`) and their
/// cached `faber-<channel>-<sha256-12>` builds sorted ascending, followed by `installed_versions`
/// sorted newest first.
pub(crate) fn installed_targets(bin_dir: &Path) -> Vec<InstalledTarget> {
    let mut targets = Vec::new();
    for channel in RollingChannel::ALL {
        if bin_dir.join(channel.slot_file_name()).is_file()
            || bin_dir.join(channel.binary_name()).is_file()
        {
            targets.push(InstalledTarget::Rolling(channel));
        }
        targets.extend(
            installed_rolling_builds(bin_dir, channel)
                .into_iter()
                .map(|hash| InstalledTarget::RollingBuild(channel, hash)),
        );
    }
    targets.extend(
        installed_versions(bin_dir)
            .into_iter()
            .map(InstalledTarget::Release),
    );
    targets
}

/// Resolve the directory that holds `faber-<version>` and the `faber` symlink. Without an explicit
/// prefix the running binary must be part of a managed install (a `faber` symlink beside it); a
/// cargo-installed or ad-hoc binary is refused instead of silently replaced.
///
/// The managed-layout check only tests sibling symlink metadata, not its target or the executable's
/// filename. Explicit `prefix` bypasses it and returns `<prefix>/bin` even if missing. With no
/// prefix, `exe` must be supplied and have a parent. Relative paths are retained as provided;
/// this helper does not canonicalize them or write files.
///
/// # Errors
///
/// Returns a message if executable location/parent is unavailable or its parent lacks a `faber`
/// symlink when no prefix was supplied.
pub(crate) fn resolve_bin_dir(
    prefix: Option<&Path>,
    exe: Option<&Path>,
) -> Result<PathBuf, String> {
    if let Some(prefix) = prefix {
        return Ok(prefix.join("bin"));
    }
    let exe = exe.ok_or_else(|| "cannot locate the running faber binary".to_owned())?;
    let parent = exe
        .parent()
        .ok_or_else(|| format!("cannot derive an install directory from {}", exe.display()))?;
    let link = parent.join("faber");
    if fs::symlink_metadata(&link).is_ok_and(|metadata| metadata.file_type().is_symlink())
        || parent.join(".faber-active").is_file()
    {
        return Ok(parent.to_path_buf());
    }
    Err(format!(
        "no managed faber install found at {}\n  cause: the running binary ({}) is not a versioned install\n  next: reinstall with install.sh, or pass --prefix <DIR>",
        parent.display(),
        exe.display()
    ))
}

/// Best-effort executable discovery; an explicit prefix can succeed even if discovery fails.
fn managed_bin_dir(prefix: Option<&Path>) -> Result<PathBuf, String> {
    let exe = std::env::current_exe().ok();
    resolve_bin_dir(prefix, exe.as_deref())
}

/// Use the running binary's build version, not the active install symlink's target version.
fn current_version() -> Result<Version, String> {
    parse_version(env!("CARGO_PKG_VERSION"))
}

/// Return the running binary's embedded git commit SHA (`FABER_BUILD_COMMIT`), when non-empty.
pub(crate) fn current_build_commit() -> Option<String> {
    option_env!("FABER_BUILD_COMMIT")
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

/// Return up to the first 10 characters of a commit SHA for concise progress output.
fn short_commit(sha: &str) -> &str {
    let end = sha
        .char_indices()
        .nth(10)
        .map_or(sha.len(), |(index, _)| index);
    &sha[..end]
}

/// Require a bare semver spelling; no tag prefix stripping or whitespace normalization.
fn parse_version(raw: &str) -> Result<Version, String> {
    Version::parse(raw).map_err(|err| format!("{raw} is not a semver version: {err}"))
}

/// Map the running OS/architecture to one of the published prebuilt archive triples. Other
/// hosts return an error before installation; this does not probe ABI or libc compatibility.
fn current_triple() -> Result<&'static str, String> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => Ok("aarch64-apple-darwin"),
        ("linux", "x86_64") => Ok("x86_64-unknown-linux-gnu"),
        ("windows", "x86_64") => Ok("x86_64-pc-windows-msvc"),
        ("windows", "aarch64") => Ok("aarch64-pc-windows-msvc"),
        (os, arch) => Err(format!(
            "no published faber binary for {arch}-{os}; releases support \
             aarch64-apple-darwin, x86_64-unknown-linux-gnu, x86_64-pc-windows-msvc, \
             and aarch64-pc-windows-msvc"
        )),
    }
}

/// Validate a 64-character ASCII hex SHA-256 string and normalize it to lowercase.
fn parse_hex_digest(raw: &str, label: &str) -> Result<String, String> {
    if raw.len() != 64 || !raw.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(format!("{label} is not a valid SHA-256 digest: {raw:?}"));
    }
    Ok(raw.to_ascii_lowercase())
}

/// Parse the first whitespace-delimited UTF-8 token as exactly 64 ASCII hex digits.
/// Returns lowercase SHA-256 text. Any trailing filename or extra tokens are ignored, so this
/// checks the digest shape, not asset identity.
///
/// # Errors
///
/// Empty, non-UTF-8, or malformed digest input returns a message without changing any files.
pub(crate) fn parse_checksum(bytes: &[u8]) -> Result<String, String> {
    let text = std::str::from_utf8(bytes)
        .map_err(|err| format!("the checksum file is not UTF-8: {err}"))?;
    let token = text
        .split_whitespace()
        .next()
        .ok_or_else(|| "the checksum file is empty".to_owned())?;
    if token.len() != 64 || !token.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(format!(
            "the checksum file does not start with a SHA-256 digest: {token:?}"
        ));
    }
    Ok(token.to_ascii_lowercase())
}

/// Inputs required to sync managed packages after activating a `faber` binary.
struct PostSyncContext<'a> {
    prefix: Option<&'a Path>,
    bin_dir: &'a Path,
    activated_binary: &'a Path,
    target_version: &'a Version,
    running_version: &'a Version,
    is_edge: bool,
    identity_schemas: Option<(&'a BTreeMap<String, u32>, Option<u32>)>,
    triple: &'a str,
    base_url: Option<&'a str>,
    with_emitters: Option<&'a WithEmitters>,
}

/// Default official emitter catalog index URL when no `--base-url` mirror is provided.
const OFFICIAL_EMITTERS_INDEX_URL: &str =
    "https://github.com/faberlang/releases/releases/download/catalog/emitters.json";
/// Fallback official external emitter when `catalog/emitters.json` is not published yet.
const DEFAULT_OFFICIAL_EMITTERS: &[&str] = &["@faberlang/faber-emit-rust"];

/// Parse an optional `--with-emitters` CLI argument before mutating the install directory.
fn parse_optional_with_emitters(raw: Option<&str>) -> Result<Option<WithEmitters>, String> {
    raw.map(parse_with_emitters).transpose()
}

/// Parse `--with-emitters <TARGETS>` (`all` or comma-separated target names / `@owner/package[@ver]`).
///
/// Short names like `rust` normalize to `@faberlang/faber-emit-rust`; `faber-emit-rust` normalizes
/// to `@faberlang/faber-emit-rust`; explicit scoped specs like `@acme/faber-emit-zig` are preserved.
///
/// # Errors
/// Returns an error if the list is empty, contains an empty segment, mixes `all` with individual
/// targets, or contains an invalid target/scoped package name.
pub(crate) fn parse_with_emitters(raw: &str) -> Result<WithEmitters, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(
            "`--with-emitters` requires at least one target name, `@owner/package`, or `all`"
                .to_owned(),
        );
    }
    let tokens: Vec<&str> = raw.split(',').map(str::trim).collect();
    if tokens.iter().any(|token| token.is_empty()) {
        return Err(format!(
            "invalid `--with-emitters` list `{raw}`: empty entry"
        ));
    }
    if tokens.len() == 1 && tokens[0].eq_ignore_ascii_case("all") {
        return Ok(WithEmitters::All);
    }
    if tokens.iter().any(|token| token.eq_ignore_ascii_case("all")) {
        return Err("`--with-emitters all` cannot be combined with explicit targets".to_owned());
    }
    let mut specs = Vec::with_capacity(tokens.len());
    let mut seen = BTreeSet::new();
    for token in tokens {
        let spec = normalize_emitter_spec(token)?;
        if seen.insert(spec.canonical_name()) {
            specs.push(spec);
        }
    }
    Ok(WithEmitters::List(specs))
}

/// Normalize one `--with-emitters` entry into a [`ScopedSpec`].
fn normalize_emitter_spec(token: &str) -> Result<ScopedSpec, String> {
    if ScopedSpec::is_scoped(token) {
        return ScopedSpec::parse(token);
    }
    let short = token.strip_prefix("faber-emit-").unwrap_or(token);
    if short.is_empty()
        || !short
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
    {
        return Err(format!(
            "invalid emitter target `{token}`; expected a target name (e.g. `rust`) or `@owner/package`"
        ));
    }
    ScopedSpec::parse(&format!("@faberlang/faber-emit-{short}"))
}

/// Discover the official `@faberlang/*` emitter list for `--with-emitters all`.
fn discover_all_official_emitters(
    base_url: Option<&str>,
    transport: &mut dyn RegistryTransport,
) -> Result<Vec<ScopedSpec>, String> {
    let index_url = match base_url {
        Some(base) => format!("{}/catalog/emitters.json", base.trim_end_matches('/')),
        None => OFFICIAL_EMITTERS_INDEX_URL.to_owned(),
    };
    match transport.fetch_bytes(&index_url) {
        Ok(bytes) => parse_emitter_index(&bytes, &index_url),
        Err(FetchError::NotFound(_)) => {
            if let Some(base) = base_url
                && !base.contains("://")
            {
                let scanned = scan_local_mirror_official_emitters(Path::new(base));
                if !scanned.is_empty() {
                    return Ok(scanned);
                }
            }
            let mut defaults = Vec::with_capacity(DEFAULT_OFFICIAL_EMITTERS.len());
            for raw in DEFAULT_OFFICIAL_EMITTERS {
                defaults.push(ScopedSpec::parse(raw)?);
            }
            Ok(defaults)
        }
        Err(FetchError::Failed(err)) => Err(err),
    }
}

/// Parse a `catalog/emitters.json` document (either a string array or `{ "emitters" | "packages": [...] }`).
fn parse_emitter_index(bytes: &[u8], url: &str) -> Result<Vec<ScopedSpec>, String> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum EmitterIndex {
        Array(Vec<String>),
        Object {
            #[serde(default, alias = "packages")]
            emitters: Vec<String>,
        },
    }
    let parsed: EmitterIndex = serde_json::from_slice(bytes)
        .map_err(|err| format!("cannot parse emitter index `{url}`: {err}"))?;
    let raw_list = match parsed {
        EmitterIndex::Array(items) => items,
        EmitterIndex::Object { emitters } => emitters,
    };
    let mut specs = Vec::with_capacity(raw_list.len());
    let mut seen = BTreeSet::new();
    for item in raw_list {
        let spec = normalize_emitter_spec(item.trim())?;
        if seen.insert(spec.canonical_name()) {
            specs.push(spec);
        }
    }
    Ok(specs)
}

/// Scan `<mirror>/catalog/*.json` for official `@faberlang/*` emitter catalogs in local mirrors.
fn scan_local_mirror_official_emitters(mirror: &Path) -> Vec<ScopedSpec> {
    let catalog_dir = mirror.join("catalog");
    let Ok(entries) = fs::read_dir(&catalog_dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("json"))
        .collect();
    paths.sort();
    let mut specs = Vec::new();
    let mut seen = BTreeSet::new();
    for path in paths {
        let Ok(bytes) = fs::read(&path) else {
            continue;
        };
        let Ok(catalog) = serde_json::from_slice::<Catalog>(&bytes) else {
            continue;
        };
        if catalog.role != PackageRole::Emitter || !catalog.package.starts_with("@faberlang/") {
            continue;
        }
        if let Ok(spec) = ScopedSpec::parse(&catalog.package)
            && seen.insert(spec.canonical_name())
        {
            specs.push(spec);
        }
    }
    specs
}

/// Determine the compatibility surface `(version, protocol_version, schema_versions)` of the newly
/// activated `faber` binary.
///
/// Resolution order:
/// 1. Probe `<binary> targets --json` (supported by faber 1.36+ binaries).
/// 2. Fall back to `schema_versions` recorded in the release's `.identity.json`, when present.
/// 3. If not a rolling channel (`--edge` / `--danger-zone`) and `target_version == running_version`,
///    fall back to the running binary's compiled-in [`FaberCompatibility::current`].
/// 4. Gracefully degrade for older pre-1.36 binaries to [`FaberCompatibility::version_only`],
///    matching major alignment, `faber` semver range, and protocol version without assuming the
///    running updater binary's IR schema versions.
pub(crate) fn resolve_target_compatibility(
    binary: &Path,
    target_version: &Version,
    identity_schemas: Option<(&BTreeMap<String, u32>, Option<u32>)>,
    running_version: &Version,
    is_edge: bool,
) -> FaberCompatibility {
    if let Some(probed) = probe_binary_compatibility(binary, target_version) {
        return probed;
    }
    if let Some((schemas, protocol_version)) = identity_schemas
        && let Some(from_identity) =
            compatibility_from_schema_map(target_version, schemas, protocol_version)
    {
        return from_identity;
    }
    if !is_edge
        && target_version == running_version
        && let Ok(current) = FaberCompatibility::current()
    {
        return current;
    }
    FaberCompatibility::version_only(target_version.clone())
}

/// Run `<binary> targets --json` and parse compiler version/schema metadata when supported.
fn probe_binary_compatibility(
    binary: &Path,
    expected_version: &Version,
) -> Option<FaberCompatibility> {
    // Invalid AIR fields must stay unconfirmed without discarding an otherwise valid old report
    // and accidentally falling back to the updater binary's own AIR capability.
    #[derive(Deserialize)]
    struct ProbedSchemaVersions {
        hir: u32,
        mir: u32,
        #[serde(default)]
        package_mir: Option<u32>,
        #[serde(default)]
        air: serde_json::Value,
        #[serde(default)]
        air_available: serde_json::Value,
        #[serde(default)]
        kir: Option<u32>,
        #[serde(default)]
        lir: Option<u32>,
    }
    #[derive(Deserialize)]
    struct ProbedTargetsJson {
        #[serde(default)]
        protocol_version: Option<u32>,
        schema_versions: ProbedSchemaVersions,
    }

    let output = Command::new(binary)
        .args(["targets", "--json"])
        .stdin(Stdio::null())
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let probed: ProbedTargetsJson = serde_json::from_slice(&output.stdout).ok()?;
    let package_mir = probed
        .schema_versions
        .package_mir
        .unwrap_or(probed.schema_versions.mir);
    let compat = FaberCompatibility::new(
        expected_version.clone(),
        probed.schema_versions.hir,
        probed.schema_versions.mir,
        package_mir,
        probed.schema_versions.kir,
    )
    .with_lir_schema(probed.schema_versions.lir)
    .with_air(
        probed
            .schema_versions
            .air
            .as_u64()
            .and_then(|n| u32::try_from(n).ok()),
        probed.schema_versions.air_available.as_bool(),
    );
    Some(match probed.protocol_version {
        Some(pv) => compat.with_protocol_version(pv),
        None => compat,
    })
}

/// Build a [`FaberCompatibility`] from a schema map (`hir`, `mir`, optional `package_mir`, `kir`, `lir`).
fn compatibility_from_schema_map(
    version: &Version,
    schemas: &BTreeMap<String, u32>,
    protocol_version: Option<u32>,
) -> Option<FaberCompatibility> {
    let hir = *schemas.get("hir")?;
    let mir = *schemas.get("mir")?;
    let package_mir = schemas.get("package_mir").copied().unwrap_or(mir);
    let kir = schemas.get("kir").copied();
    let lir = schemas.get("lir").copied();
    let compat =
        FaberCompatibility::new(version.clone(), hir, mir, package_mir, kir).with_lir_schema(lir);
    Some(match protocol_version {
        Some(pv) => compat.with_protocol_version(pv),
        None => compat,
    })
}

/// Resolve the `.faber` home directory holding `emitters/`, `libraries/`, `packages/`, and
/// `development-links/`. Explicit `--prefix` isolates packages under `<prefix>` so tests and
/// custom installs never mutate `$HOME/.faber`.
fn resolve_package_home(prefix: Option<&Path>, bin_dir: &Path) -> Result<PathBuf, String> {
    if let Some(prefix) = prefix {
        return Ok(faber_cli::package::absolutize_path(prefix));
    }
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from)
        && home.is_absolute()
    {
        return Ok(home.join(".faber"));
    }
    bin_dir
        .parent()
        .map(faber_cli::package::absolutize_path)
        .ok_or_else(|| "cannot determine faber package home directory".to_owned())
}

/// Sync all already-installed managed packages and install any `--with-emitters` requests for the
/// newly activated `faber` binary. Failures are captured as non-fatal warnings so the activated
/// compiler update remains successful.
fn sync_packages_after_activation(
    ctx: &PostSyncContext<'_>,
    transport: &mut dyn RegistryTransport,
) -> PostUpdateSyncOutcome {
    let compat = resolve_target_compatibility(
        ctx.activated_binary,
        ctx.target_version,
        ctx.identity_schemas,
        ctx.running_version,
        ctx.is_edge,
    );
    let home = match resolve_package_home(ctx.prefix, ctx.bin_dir) {
        Ok(home) => home,
        Err(err) => {
            return PostUpdateSyncOutcome {
                compat,
                reports: Vec::new(),
                warnings: vec![format!("cannot sync installed packages: {err}")],
            };
        }
    };

    let options = InstallOptions {
        force: false,
        host_triple: Some(ctx.triple),
        base_url: ctx.base_url,
    };
    let verify = |binary: &Path, target: &str| {
        release_registry::verify_emitter_capabilities(binary, target, &compat)
    };

    let mut reports = Vec::new();
    let mut warnings = Vec::new();
    let mut handled = BTreeSet::new();

    match release_registry::sync_installed_packages_for_faber(
        &home, &compat, &options, transport, &verify,
    ) {
        Ok(sync_reports) => {
            for report in sync_reports {
                handled.insert(report.package.clone());
                if let PackageSyncStatus::Failed { reason } = &report.status {
                    warnings.push(format_sync_warning(
                        &report.package,
                        &compat.version,
                        reason,
                        false,
                    ));
                }
                reports.push(report);
            }
        }
        Err(err) => warnings.push(format!("cannot sync installed packages: {err}")),
    }

    if let Some(selection) = ctx.with_emitters {
        install_requested_emitters(
            &home,
            &compat,
            &options,
            selection,
            &handled,
            transport,
            &verify,
            &mut reports,
            &mut warnings,
        );
    }

    PostUpdateSyncOutcome {
        compat,
        reports,
        warnings,
    }
}

/// Install any emitters requested via `--with-emitters` that were not already synced.
#[allow(clippy::too_many_arguments)]
fn install_requested_emitters(
    home: &Path,
    compat: &FaberCompatibility,
    options: &InstallOptions<'_>,
    selection: &WithEmitters,
    already_synced: &BTreeSet<String>,
    transport: &mut dyn RegistryTransport,
    verify: &dyn Fn(&Path, &str) -> Result<(), String>,
    reports: &mut Vec<PackageSyncReport>,
    warnings: &mut Vec<String>,
) {
    let specs = match selection {
        WithEmitters::All => match discover_all_official_emitters(options.base_url, transport) {
            Ok(specs) => specs,
            Err(err) => {
                warnings.push(format!("cannot discover official emitters: {err}"));
                return;
            }
        },
        WithEmitters::List(specs) => specs.clone(),
    };

    for spec in specs {
        let canonical = spec.canonical_name();
        if spec.version.is_none() && already_synced.contains(&canonical) {
            continue;
        }
        if let Some(target) = spec.package.strip_prefix("faber-emit-")
            && release_registry::has_dev_link(home, target)
        {
            reports.push(PackageSyncReport {
                package: canonical,
                status: PackageSyncStatus::SkippedDevLink {
                    target: target.to_owned(),
                },
            });
            continue;
        }
        match release_registry::install_scoped(home, &spec, compat, options, transport, verify) {
            Ok(ScopedInstallOutcome::Installed(summary)) => {
                let status = match summary.previous_version {
                    None => PackageSyncStatus::Installed {
                        version: summary.version,
                    },
                    Some(prev) if summary.reused_local && prev == summary.version => {
                        PackageSyncStatus::UpToDate {
                            version: summary.version,
                        }
                    }
                    Some(prev) if summary.reused_local => PackageSyncStatus::SwitchedLocal {
                        from: prev,
                        to: summary.version,
                    },
                    Some(prev) => PackageSyncStatus::Updated {
                        from: prev,
                        to: summary.version,
                    },
                };
                reports.push(PackageSyncReport {
                    package: summary.package,
                    status,
                });
            }
            Ok(ScopedInstallOutcome::FallbackToSource(_)) => {
                let reason = format!(
                    "package `{canonical}` has no published release catalog or identity-backed releases"
                );
                warnings.push(format_sync_warning(
                    &canonical,
                    &compat.version,
                    &reason,
                    true,
                ));
                reports.push(PackageSyncReport {
                    package: canonical,
                    status: PackageSyncStatus::Failed { reason },
                });
            }
            Err(reason) => {
                warnings.push(format_sync_warning(
                    &canonical,
                    &compat.version,
                    &reason,
                    true,
                ));
                reports.push(PackageSyncReport {
                    package: canonical,
                    status: PackageSyncStatus::Failed { reason },
                });
            }
        }
    }
}

/// Format a clear, non-fatal warning when a package has no compatible release or fails to sync.
fn format_sync_warning(
    package: &str,
    faber_version: &Version,
    reason: &str,
    is_new_install: bool,
) -> String {
    let command = if is_new_install {
        format!("faber library install {package}")
    } else {
        format!("faber library update {package}")
    };
    if reason.contains("no compatible release") || reason.contains("incompatible") {
        format!(
            "{package} has no release compatible with faber {faber_version} ({reason}); run '{command}' once published"
        )
    } else {
        format!(
            "could not sync {package} for faber {faber_version} ({reason}); run '{command}' once published"
        )
    }
}

/// Print post-activation sync status lines to stdout and non-fatal warnings to stderr.
fn print_sync_outcome(outcome: &PostUpdateSyncOutcome) {
    for report in &outcome.reports {
        match &report.status {
            PackageSyncStatus::UpToDate { version } => {
                println!("  package:  {} {version} (up to date)", report.package);
            }
            PackageSyncStatus::SwitchedLocal { from, to } => {
                println!("  package:  {} {from} -> {to} (cached)", report.package);
            }
            PackageSyncStatus::Updated { from, to } => {
                println!("  package:  {} {from} -> {to} (updated)", report.package);
            }
            PackageSyncStatus::Installed { version } => {
                println!("  package:  {} {version} (installed)", report.package);
            }
            PackageSyncStatus::SkippedDevLink { target } => {
                println!(
                    "  package:  {} skipped (active development link for `{target}`)",
                    report.package
                );
            }
            PackageSyncStatus::Failed { .. } => {}
        }
    }
    for warning in &outcome.warnings {
        eprintln!("warning: {warning}");
    }
}
