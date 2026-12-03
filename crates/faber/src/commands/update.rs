//! Release discovery and managed binary installation for update/uninstall/versions commands.
//!
//! This is product tooling, not compiler analysis or a language-package resolver. CLI argument
//! records arrive from clap; release metadata and assets arrive from GitHub or an explicit asset
//! mirror. The managed layout uses versioned binaries and a relative active symlink:
//!
//! ```text
//! <prefix>/bin/faber-edge
//! <prefix>/bin/faber-1.14.0
//! <prefix>/bin/faber-1.13.0
//! <prefix>/bin/faber -> faber-1.14.0
//! ```
//!
//! Without a prefix, directory resolution requires a sibling `faber` symlink beside the running
//! executable; an explicit prefix selects its `bin` subdirectory without that check. Release-list
//! selection ignores drafts/prereleases and compares semver within a bounded page scan. An exact
//! version bypasses discovery; an existing versioned file is reused without re-verification. Edge
//! mode (`--edge`) targets the rolling `faber-edge` prerelease tag, verifies archive and provenance
//! digests before replacing the `faber-edge` slot atomically, and skips downloading when the
//! existing `faber-edge` binary already matches `binarySha256`.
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
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use clap::Args;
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
    message: String,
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
/// Release tag for rolling builds of `main` in `RELEASES_REPO`.
const EDGE_TAG: &str = "faber-edge";
/// GitHub single-tag release endpoint for the rolling edge channel.
const EDGE_RELEASE_API: &str =
    "https://api.github.com/repos/faberlang/releases/releases/tags/faber-edge";
/// Managed binary filename for the rolling edge slot inside `<prefix>/bin`.
pub(crate) const EDGE_BINARY_NAME: &str = "faber-edge";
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
/// Clap rejects `check` with `version` and `edge` with `version`; direct Rust construction does
/// not enforce those conflicts. Check mode ignores all install/mirror options. Otherwise the
/// handler resolves a release (or the rolling `faber-edge` build when `--edge` is set), selects a
/// supported host triple, stages missing or updated binaries, and switches the active link.
/// In-place activation is not based on which version is newest: an exact version can intentionally
/// roll back, and already-installed semver binaries are trusted by path rather than checked again.
#[derive(Args, Debug)]
pub struct UpdateArgs {
    /// Report whether a newer public release (or newer edge build with `--edge`) exists; do not
    /// install. Uses the running binary's build version (or embedded commit for `--edge`) and the
    /// public release API, not the active symlink.
    #[arg(long, conflicts_with = "version")]
    pub check: bool,

    /// Install the latest rolling `faber-edge` prerelease (newest build of `main`, rebuilt
    /// roughly every 30 minutes on macOS and hourly on Linux) into the `faber-edge` slot.
    /// Combined with `--check`, compares the running binary's embedded build commit against the
    /// latest edge build for this platform.
    #[arg(long, conflicts_with = "version")]
    pub edge: bool,

    /// Install this exact semver version, including switching versions or rolling back. `None`
    /// selects the newest stable release visible in the bounded public release-list scan. Supplied
    /// versions are parsed as-is; tags/prefixes are not stripped.
    #[arg(long, value_name = "VERSION")]
    pub version: Option<String>,

    /// Release asset base URL or directory (default: the public release host). `None` uses GitHub
    /// downloads; `<base>/faber-v<version>/<asset>` (or `<base>/faber-edge/<asset>` with `--edge`)
    /// is appended. This changes asset retrieval only, not latest-release discovery or check mode.
    /// HTTP mirror requests receive the configured GitHub token as well, so callers must trust the
    /// destination before supplying it.
    #[arg(long = "base-url", value_name = "URL")]
    pub base_url: Option<String>,

    /// Install prefix; `faber-<version>`, `faber-edge`, and the `faber` symlink live under
    /// `<PREFIX>/bin`. `None` uses the running executable's parent only if a sibling `faber`
    /// symlink is present; it does not guess a prefix for an unmanaged binary.
    #[arg(long, value_name = "DIR")]
    pub prefix: Option<PathBuf>,
}

/// Selection and location of managed binaries to remove.
///
/// Clap rejects conflicting selectors (`all`, `edge`, `version`). With none supplied, the active
/// symlink's managed target (`faber-<semver>` or `faber-edge`) is selected; removal does not
/// automatically activate another remaining version.
#[derive(Args, Debug)]
pub struct UninstallArgs {
    /// Remove one exact semver version; `None` selects the active version unless `all` or `edge`
    /// is set. An already missing versioned file is reported but not treated as an error.
    #[arg(long, value_name = "VERSION")]
    pub version: Option<String>,

    /// Remove the installed rolling `faber-edge` binary (and unlink `bin/faber` when active).
    /// An already missing `faber-edge` file is reported but not treated as an error.
    #[arg(long, conflicts_with_all = ["version", "all"])]
    pub edge: bool,

    /// Remove all recognized managed binaries (`faber-<semver>` and `faber-edge`) and the `faber`
    /// symlink. Leaves an ordinary file named `faber` alone. Direct Rust construction with
    /// multiple selectors gives `all` precedence, though clap rejects those combinations.
    #[arg(long, conflicts_with = "version")]
    pub all: bool,

    /// Install prefix whose `bin` directory is examined. `None` requires a sibling `faber` symlink
    /// beside the running executable.
    #[arg(long, value_name = "DIR")]
    pub prefix: Option<PathBuf>,
}

/// Location of the managed install to list, without network access or modifications.
///
/// Lists `edge` (when installed) followed by recognized semver filenames newest first and marks
/// the active symlink basename when it matches. An unreadable/missing directory appears as an
/// empty inventory.
#[derive(Args, Debug)]
pub struct VersionsArgs {
    /// Install prefix whose `bin` directory is examined. `None` requires a sibling `faber` symlink
    /// beside the running executable.
    #[arg(long, value_name = "DIR")]
    pub prefix: Option<PathBuf>,
}

/// One managed binary entry in `<prefix>/bin`: either the rolling edge slot or a semver release.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum InstalledTarget {
    /// Rolling `faber-edge` binary.
    Edge,
    /// Immutable `faber-<semver>` release binary.
    Release(Version),
}

impl InstalledTarget {
    /// Basename inside `<prefix>/bin`.
    pub(crate) fn file_name(&self) -> String {
        match self {
            Self::Edge => EDGE_BINARY_NAME.to_owned(),
            Self::Release(version) => format!("faber-{version}"),
        }
    }

    /// Short display label used by `faber versions` and `faber uninstall`.
    pub(crate) fn display_name(&self) -> String {
        match self {
            Self::Edge => "edge".to_owned(),
            Self::Release(version) => version.to_string(),
        }
    }

    /// Parse a managed symlink basename (`faber-edge` or `faber-<semver>`).
    pub(crate) fn from_file_name(name: &str) -> Option<Self> {
        if name == EDGE_BINARY_NAME {
            return Some(Self::Edge);
        }
        name.strip_prefix("faber-")
            .and_then(|raw| Version::parse(raw).ok())
            .map(Self::Release)
    }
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

/// Asset names selected from `faber-edge` for one host triple, before fetching asset contents.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EdgeAssetSelection {
    /// Semver embedded in the archive filename (`faber-v<version>-<triple>.tar.gz`).
    pub(crate) version: Version,
    /// Release tag (`faber-edge`).
    pub(crate) tag: String,
    /// Human-facing release page URL, possibly empty.
    pub(crate) url: String,
    /// Selected archive filename (`faber-v<version>-<triple>.tar.gz`).
    pub(crate) archive_name: String,
    /// Companion checksum filename (`<archive_name>.sha256`).
    pub(crate) checksum_name: String,
    /// Matching `faber-v<version>-<triple>.identity.json` asset name (required for provenance).
    pub(crate) identity_name: String,
    /// Platform `edge-<triple>.json` asset name, when listed.
    pub(crate) metadata_name: Option<String>,
}

/// Resolved rolling edge release ready for `--check` reporting or installation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EdgeRelease {
    /// Crate semver from the archive filename.
    pub(crate) version: Version,
    /// Release tag (`faber-edge`).
    pub(crate) tag: String,
    /// Human-facing release page URL, possibly empty.
    pub(crate) url: String,
    /// Selected archive filename (`faber-v<version>-<triple>.tar.gz`).
    pub(crate) archive_name: String,
    /// Companion checksum filename (`<archive_name>.sha256`).
    pub(crate) checksum_name: String,
    /// Full git commit SHA from the required `identity.json` receipt.
    pub(crate) commit: String,
    /// UTC build timestamp from `edge-<triple>.json`, when supplied.
    pub(crate) built_at: Option<String>,
    /// Expected lowercase archive SHA-256 from the required `identity.json` receipt.
    pub(crate) archive_sha256: String,
    /// Expected lowercase extracted binary SHA-256 from the required `identity.json` receipt.
    pub(crate) binary_sha256: String,
}

/// Comparison verdict for `faber update --edge --check`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EdgeCheckStatus {
    /// Running binary's embedded commit matches the latest edge build.
    UpToDate,
    /// Latest edge build differs from the running binary's commit (or build commit is absent).
    UpdateAvailable,
}

/// Whether `install_edge_release` downloaded a new binary or reused an identical `faber-edge`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EdgeInstallOutcome {
    /// Downloaded, verified, and atomically replaced `faber-edge`.
    Installed,
    /// Existing `faber-edge` already matched the remote `binarySha256`.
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
        if args.edge {
            check_for_edge_update();
        } else {
            check_for_update();
        }
        return;
    }
    let result = if args.edge {
        run_update_edge(args)
    } else {
        run_update(args)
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

/// Print installed managed targets (`edge` first when present, then descending semver versions)
/// and mark a matching active symlink basename with `*`. Resolution failure exits 1; unreadable
/// inventories print as empty rather than failing. Does not read release metadata or modify the
/// install.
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
    let active = active_version(&bin_dir);
    let targets = installed_targets(&bin_dir);
    if targets.is_empty() {
        println!("no installed faber versions in {}", bin_dir.display());
        return;
    }
    for target in &targets {
        let name = target.file_name();
        let mark = if active.as_deref() == Some(name.as_str()) {
            "*"
        } else {
            " "
        };
        println!("{mark} {}", target.display_name());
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
    println!("faber {current}");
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

/// Compare the running binary's embedded build commit with the latest `faber-edge` build for this
/// platform independently of the install layout. A differing commit (or missing build commit) is
/// outcome 1, a lookup/metadata/host error is 2, and a matching commit returns normally.
fn check_for_edge_update() {
    let current = match current_version() {
        Ok(current) => current,
        Err(message) => {
            eprintln!("error: {message}");
            std::process::exit(2);
        }
    };
    let triple = match current_triple() {
        Ok(triple) => triple,
        Err(message) => {
            eprintln!("error: {message}");
            std::process::exit(2);
        }
    };
    let edge = match latest_edge_release(DOWNLOAD_BASE, triple) {
        Ok(edge) => edge,
        Err(error) => {
            eprintln!("error: {error}");
            std::process::exit(2);
        }
    };
    let current_commit = current_build_commit();
    let status = match edge_update_status(current_commit.as_deref(), &edge.commit) {
        Ok(status) => status,
        Err(message) => {
            eprintln!("error: {message}");
            std::process::exit(2);
        }
    };

    match current_commit.as_deref() {
        Some(commit) => println!("faber {current} ({})", short_commit(commit)),
        None => println!("faber {current} (unknown commit)"),
    }
    println!(
        "latest edge build ({triple}): {}",
        format_edge_summary(&edge)
    );
    match status {
        EdgeCheckStatus::UpToDate => println!("up to date"),
        EdgeCheckStatus::UpdateAvailable => {
            if !edge.url.is_empty() {
                println!("  release: {}", edge.url);
            }
            println!("update available: faber update --edge");
            std::process::exit(1);
        }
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

/// Resolve the target and destination, stage only a missing versioned file, then switch the link.
/// Reuses any existing file at the versioned path without checksum or executable validation. Prints
/// progress; any failure after staging may leave an inactive installed binary behind.
fn run_update(args: &UpdateArgs) -> Result<(), UpdateError> {
    let current = current_version()?;
    let target = match args.version.as_deref() {
        Some(raw) => parse_version(raw)?,
        None => latest_release()?.version,
    };
    let bin_dir = managed_bin_dir(args.prefix.as_deref())?;
    let triple = current_triple()?;
    let base = args
        .base_url
        .as_deref()
        .unwrap_or(DOWNLOAD_BASE)
        .trim_end_matches('/');
    let target_name = format!("faber-{target}");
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
        println!("active:     {target_name} (already active)");
        return Ok(());
    }

    point_symlink(&bin_dir, &target)?;
    println!("active:     {target_name}");
    Ok(())
}

/// Resolve the rolling `faber-edge` build for this host, replace `faber-edge` when changed, and
/// point `faber` at `faber-edge`. Skips the archive download when the existing `faber-edge` file
/// already matches the remote `binarySha256`.
fn run_update_edge(args: &UpdateArgs) -> Result<(), UpdateError> {
    let current = current_version()?;
    let bin_dir = managed_bin_dir(args.prefix.as_deref())?;
    let triple = current_triple()?;
    let base = args
        .base_url
        .as_deref()
        .unwrap_or(DOWNLOAD_BASE)
        .trim_end_matches('/');
    let edge = latest_edge_release(base, triple)?;
    let target_path = bin_dir.join(EDGE_BINARY_NAME);
    let active = active_version(&bin_dir);

    let current_label = match current_build_commit() {
        Some(commit) => format!("{current} ({})", short_commit(&commit)),
        None => current.to_string(),
    };
    let remote_label = format!("edge {} ({})", edge.version, short_commit(&edge.commit));

    println!("faber update --edge — {current_label} -> {remote_label} ({triple})");
    println!("  bin:      {}", bin_dir.display());
    if let Some(built_at) = edge.built_at.as_deref() {
        println!("  built:    {built_at}");
    }

    let downloaded = if edge_binary_matches(&target_path, &edge.binary_sha256) {
        println!("  binary:   {} (already up to date)", target_path.display());
        false
    } else {
        println!("  download: {base}/{}/{}", edge.tag, edge.archive_name);
        matches!(
            install_edge_release(base, &edge, &bin_dir)?,
            EdgeInstallOutcome::Installed
        )
    };

    if active.as_deref() == Some(EDGE_BINARY_NAME) {
        ensure_fsh_symlink(&bin_dir)?;
        if downloaded {
            println!("active:     {EDGE_BINARY_NAME}");
        } else {
            println!("active:     {EDGE_BINARY_NAME} (already active)");
        }
        return Ok(());
    }

    point_symlink_name(&bin_dir, EDGE_BINARY_NAME)?;
    println!("active:     {EDGE_BINARY_NAME}");
    Ok(())
}

/// Remove all, explicit, edge, or active managed binaries, reporting missing files without
/// failing.
///
/// `all` removes only a symlink at `bin/faber`; single-target removal unlinks `bin/faber` when its
/// previously read target basename matches. No replacement version is activated. Inventory and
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
        installed_targets(&bin_dir)
    } else if args.edge {
        vec![InstalledTarget::Edge]
    } else if let Some(raw) = args.version.as_deref() {
        vec![InstalledTarget::Release(parse_version(raw)?)]
    } else {
        active
            .as_deref()
            .and_then(InstalledTarget::from_file_name)
            .map(|target| vec![target])
            .ok_or_else(|| {
                "no active faber version to remove; pass --version <VERSION>, --edge, or --all"
                    .to_owned()
            })?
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
        if !args.all && active.as_deref() == Some(name.as_str()) && !removed_link {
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
            .map(InstalledTarget::display_name)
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

/// Resolve the newest `faber-edge` rolling build for `triple`, fetching its release listing from
/// GitHub and its optional metadata and identity receipts from `base`.
///
/// # Errors
///
/// Returns an `UpdateError` when the release API, asset selection, metadata download, or
/// provenance cross-check fails.
pub(crate) fn latest_edge_release(base: &str, triple: &str) -> Result<EdgeRelease, UpdateError> {
    let body = http_get(EDGE_RELEASE_API)?;
    let release: EdgeReleaseJson = serde_json::from_slice(&body)
        .map_err(|err| format!("cannot parse the edge release from {EDGE_RELEASE_API}: {err}"))?;
    let selection = select_edge_assets(&release, triple)?;
    let metadata = match selection.metadata_name.as_deref() {
        Some(name) => {
            let url = format!("{base}/{}/{name}", selection.tag);
            let raw = fetch_location(&url)?;
            let parsed: EdgeMetadataJson = serde_json::from_slice(&raw)
                .map_err(|err| format!("cannot parse edge metadata from {url}: {err}"))?;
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

/// Select the newest archive and companion asset names for `triple` from a `faber-edge` release
/// payload without I/O.
///
/// If a version bump briefly leaves two archives for the same triple before cleanup removes the
/// older one, the archive with the highest semver wins.
///
/// # Errors
///
/// Refuses draft releases, missing platform archives, missing `.sha256` checksums, or missing
/// `.identity.json` provenance receipts.
pub(crate) fn select_edge_assets(
    release: &EdgeReleaseJson,
    triple: &str,
) -> Result<EdgeAssetSelection, String> {
    if release.draft {
        return Err(format!(
            "edge release {EDGE_TAG} in {RELEASES_REPO} is a draft"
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
        format!("no edge archive for {triple} found in {RELEASES_REPO} ({EDGE_TAG})")
    })?;
    let checksum_name = format!("{archive_name}.sha256");
    if !release
        .assets
        .iter()
        .any(|asset| asset.name == checksum_name)
    {
        return Err(format!(
            "edge release {EDGE_TAG} is missing checksum asset {checksum_name}"
        ));
    }
    let identity_name = format!("{TAG_PREFIX}{version}-{triple}.identity.json");
    if !release
        .assets
        .iter()
        .any(|asset| asset.name == identity_name)
    {
        return Err(format!(
            "edge release {EDGE_TAG} is missing identity asset {identity_name}"
        ));
    }
    let expected_metadata = format!("edge-{triple}.json");
    let metadata_name = release
        .assets
        .iter()
        .any(|asset| asset.name == expected_metadata)
        .then_some(expected_metadata);
    let tag = if release.tag_name.is_empty() {
        EDGE_TAG.to_owned()
    } else {
        release.tag_name.clone()
    };
    Ok(EdgeAssetSelection {
        version,
        tag,
        url: release.html_url.clone(),
        archive_name,
        checksum_name,
        identity_name,
        metadata_name,
    })
}

/// Combine selected edge asset names with parsed `edge-<triple>.json` and required `identity.json`
/// payloads, validating digest shapes and detecting mid-publish rotation mismatches.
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
            "edge release {EDGE_TAG} identity asset {} is missing archive",
            selection.identity_name
        ));
    }
    if id_archive != selection.archive_name {
        return Err(format!(
            "edge release {EDGE_TAG} rotated during resolution: identity names {id_archive}, release lists {}; retry faber update --edge",
            selection.archive_name
        ));
    }
    let commit = identity.source_commit.trim();
    if commit.is_empty() {
        return Err(format!(
            "edge release {EDGE_TAG} identity asset {} is missing sourceCommit",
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
            "edge release {EDGE_TAG} rotated during resolution: edge metadata has {}, identity has {}; retry faber update --edge",
            short_commit(meta),
            short_commit(commit)
        ));
    }

    Ok(EdgeRelease {
        version: selection.version,
        tag: selection.tag,
        url: selection.url,
        archive_name: selection.archive_name,
        checksum_name: selection.checksum_name,
        commit: commit.to_owned(),
        built_at,
        archive_sha256,
        binary_sha256,
    })
}

/// Compare the running binary's embedded build commit with the resolved edge release's commit.
///
/// # Errors
///
/// Returns a message when `remote_commit` is empty.
pub(crate) fn edge_update_status(
    current_commit: Option<&str>,
    remote_commit: &str,
) -> Result<EdgeCheckStatus, String> {
    let remote = remote_commit.trim();
    if remote.is_empty() {
        return Err(format!(
            "edge release {EDGE_TAG} metadata does not include a source commit"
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

/// Fetch a bounded body with GitHub request headers and the first nonempty token, when present.
/// Non-2xx responses are errors; 403/429 add token/rate-limit guidance. The same headers, including
/// authorization, are used for arbitrary caller-supplied initial asset hosts, not just the public
/// API. The HTTP client handles bounded redirects and drops authorization on authority changes;
/// this helper itself neither restricts hosts nor requires HTTPS.
fn http_get(url: &str) -> Result<Vec<u8>, String> {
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
    let response = faber_leaf::http::fetch(url, &headers, MAX_DOWNLOAD_BYTES)
        .map_err(|err| format!("cannot reach {url}: {err}"))?;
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
    let archive = fetch_location(&archive_url)?;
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
    let target = bin_dir.join(format!("faber-{version}"));
    if let Err(err) = fs::rename(&staged, &target) {
        fs::remove_file(&staged).ok();
        return Err(UpdateError::cant_create(format!(
            "cannot install {}: {err}",
            target.display()
        )));
    }
    Ok(())
}

/// Download, verify, and atomically stage the rolling `faber-edge` binary inside `bin_dir`.
///
/// Skips downloading and returns [`EdgeInstallOutcome::AlreadyUpToDate`] when `bin_dir/faber-edge`
/// already exists and its SHA-256 matches `edge.binary_sha256`. Otherwise verifies the archive
/// checksum, provenance `archiveSha256`, and extracted `binarySha256` before renaming over
/// `faber-edge`. Does not switch the `faber` symlink.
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
    let target = bin_dir.join(EDGE_BINARY_NAME);
    if edge_binary_matches(&target, &edge.binary_sha256) {
        return Ok(EdgeInstallOutcome::AlreadyUpToDate);
    }

    let archive_url = format!("{base}/{}/{}", edge.tag, edge.archive_name);
    let checksum_url = format!("{base}/{}/{}", edge.tag, edge.checksum_name);
    let archive = fetch_location(&archive_url)?;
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
            "edge release {} rotated during download for {archive_url}\n  identity: {}\n  actual:   {actual}\n  retry faber update --edge",
            edge.tag, edge.archive_sha256
        )
        .into());
    }

    fs::create_dir_all(bin_dir).map_err(|err| {
        UpdateError::cant_create(format!("cannot create {}: {err}", bin_dir.display()))
    })?;
    let staged = bin_dir.join(format!(".{EDGE_BINARY_NAME}.tmp"));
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
    if let Err(err) = fs::rename(&staged, &target) {
        fs::remove_file(&staged).ok();
        return Err(UpdateError::cant_create(format!(
            "cannot install {}: {err}",
            target.display()
        )));
    }
    Ok(EdgeInstallOutcome::Installed)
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

/// Extract `bin/faber` to `dest`, returning the extracted file's lowercase SHA-256 digest.
fn extract_bin_with_digest(archive: &[u8], dest: &Path) -> Result<String, UpdateError> {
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
        if path != Path::new("bin/faber") {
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
    point_symlink_name(bin_dir, &format!("faber-{version}"))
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

#[cfg(not(unix))]
pub(crate) fn ensure_fsh_symlink(_bin_dir: &Path) -> Result<(), UpdateError> {
    Ok(())
}

/// Refuse activation on non-Unix platforms rather than installing a different link layout.
/// Does not modify the filesystem.
///
/// # Errors
///
/// Always returns a generic update failure explaining the Unix symlink requirement.
#[cfg(not(unix))]
pub(crate) fn point_symlink(bin_dir: &Path, version: &Version) -> Result<(), UpdateError> {
    point_symlink_name(bin_dir, &format!("faber-{version}"))
}

/// Refuse activation on non-Unix platforms rather than installing a different link layout.
///
/// # Errors
///
/// Always returns a generic update failure explaining the Unix symlink requirement.
#[cfg(not(unix))]
pub(crate) fn point_symlink_name(_bin_dir: &Path, _target_name: &str) -> Result<(), UpdateError> {
    Err("faber updates require a Unix filesystem (symlinks)"
        .to_owned()
        .into())
}

/// Return the active link target's UTF-8 basename without validating semver or target existence.
/// `None` covers non-symlinks, read errors, missing basenames, and non-UTF-8 names. Absolute or
/// out-of-directory targets are accepted; only the basename is returned to inventory/removal code.
pub(crate) fn active_version(bin_dir: &Path) -> Option<String> {
    fs::read_link(bin_dir.join("faber"))
        .ok()
        .and_then(|target| target.file_name()?.to_str().map(str::to_owned))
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
        let Some(raw) = name.strip_prefix("faber-") else {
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

/// List all recognized managed binaries: `edge` first (when `faber-edge` is present as a file),
/// followed by `installed_versions` sorted newest first.
pub(crate) fn installed_targets(bin_dir: &Path) -> Vec<InstalledTarget> {
    let mut targets = Vec::new();
    if bin_dir.join(EDGE_BINARY_NAME).is_file() {
        targets.push(InstalledTarget::Edge);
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
    if fs::symlink_metadata(&link).is_ok_and(|metadata| metadata.file_type().is_symlink()) {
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
fn current_build_commit() -> Option<String> {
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

/// Map the running OS/architecture to one of the two published prebuilt archive triples. Other
/// hosts return an error before installation; this does not probe ABI or libc compatibility.
fn current_triple() -> Result<&'static str, String> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => Ok("aarch64-apple-darwin"),
        ("linux", "x86_64") => Ok("x86_64-unknown-linux-gnu"),
        (os, arch) => Err(format!(
            "no published faber binary for {arch}-{os}; releases support \
             aarch64-apple-darwin and x86_64-unknown-linux-gnu"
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
