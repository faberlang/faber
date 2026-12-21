//! Runtime channel version formatting and origin-tag commit verification (`--version [--verify]`).
//!
//! A single compiled release binary can be promoted across `danger-zone`, `edge`, and a stable
//! minor release without recompiling. Runtime channel detection reads the resolved executable
//! filename so rolling installs (`faber-danger-zone-*`, `faber-edge-*`) always identify their
//! channel cleanly in `--version`, while `--version --verify` checks the embedded build commit
//! against the live `faberlang/faber` release tag and `faberlang/releases` rolling manifests.

use std::path::Path;

use serde::Deserialize;

use super::update;

const ORIGIN_TAG_API_BASE: &str = "https://api.github.com/repos/faberlang/faber/git/ref/tags";
const RELEASES_DOWNLOAD_BASE: &str = "https://github.com/faberlang/releases/releases/download";

/// Runtime release channel inferred from an installed executable's filename.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RuntimeChannel {
    DangerZone,
    Edge,
}

impl RuntimeChannel {
    /// Hyphenated prerelease-style channel label appended to the base version.
    #[must_use]
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::DangerZone => "danger-zone",
            Self::Edge => "edge",
        }
    }
}

/// Infer the installed channel from an executable filename (e.g. `faber-edge-a1b2c3d4e5f6`).
#[must_use]
pub(crate) fn channel_from_exe_name(file_name: &str) -> Option<RuntimeChannel> {
    let stem = file_name.strip_suffix(".exe").unwrap_or(file_name);
    if stem == "faber-danger-zone" || stem.starts_with("faber-danger-zone-") {
        return Some(RuntimeChannel::DangerZone);
    }
    if stem == "faber-edge" || stem.starts_with("faber-edge-") {
        return Some(RuntimeChannel::Edge);
    }
    None
}

/// Infer the installed channel from an executable path, following symlinks when possible.
///
/// Recognizes both versioned toolchain paths (`toolchains/edge-<hash>/bin/faber`,
/// `toolchains/danger-zone-<hash>/bin/faber`) and legacy flat filenames (`faber-edge-*`,
/// `faber-danger-zone-*`).
#[must_use]
pub(crate) fn channel_from_exe_path(path: &Path) -> Option<RuntimeChannel> {
    if let Some(id) = faber_cli::package::toolchain::toolchain_id_from_exe(path) {
        return match id {
            faber_cli::package::toolchain::ToolchainId::Edge(_) => Some(RuntimeChannel::Edge),
            faber_cli::package::toolchain::ToolchainId::DangerZone(_) => {
                Some(RuntimeChannel::DangerZone)
            }
            faber_cli::package::toolchain::ToolchainId::Release(_) => None,
        };
    }
    if let Ok(resolved) = std::fs::canonicalize(path)
        && let Some(name) = resolved.file_name().and_then(|value| value.to_str())
        && let Some(channel) = channel_from_exe_name(name)
    {
        return Some(channel);
    }
    path.file_name()
        .and_then(|value| value.to_str())
        .and_then(channel_from_exe_name)
}

/// Format a user-facing version string from the compile-time display version and runtime channel.
///
/// Rolling installs (`danger-zone`, `edge`) replace any `+...` build suffix with `-<channel>` so
/// a promoted binary never displays a plain unreleased minor version when installed from a rolling
/// channel.
#[must_use]
pub(crate) fn format_runtime_version(
    base_display_version: &str,
    channel: Option<RuntimeChannel>,
) -> String {
    let Some(channel) = channel else {
        return base_display_version.to_owned();
    };
    let core = base_display_version
        .split_once('+')
        .map_or(base_display_version, |(prefix, _)| prefix);
    let suffix = format!("-{}", channel.label());
    if core.ends_with(&suffix) {
        return core.to_owned();
    }
    format!("{core}{suffix}")
}

/// Return the active display version for the running `faber` executable.
#[must_use]
pub(crate) fn runtime_display_version() -> String {
    let channel = std::env::current_exe()
        .ok()
        .and_then(|path| channel_from_exe_path(&path));
    format_runtime_version(env!("FABER_DISPLAY_VERSION"), channel)
}

/// Live origin refs checked by `faber --version --verify`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct OriginVerificationRefs {
    pub(crate) release_tag: String,
    pub(crate) release_tag_commit: Option<String>,
    pub(crate) edge_commit: Option<String>,
    pub(crate) danger_zone_commit: Option<String>,
}

/// Outcome of comparing the running binary's embedded commit against origin refs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum VerificationOutcome {
    Released { tag: String, commit: String },
    Edge { commit: String, release_tag: String },
    DangerZone { commit: String },
    Unverified { commit: String, release_tag: String },
    MissingCommit,
}

impl VerificationOutcome {
    /// Exit code: `0` when verified against an origin release or channel, `1` when unverified.
    #[must_use]
    pub(crate) const fn exit_code(&self) -> i32 {
        match self {
            Self::Released { .. } | Self::Edge { .. } | Self::DangerZone { .. } => 0,
            Self::Unverified { .. } | Self::MissingCommit => 1,
        }
    }

    /// Human-readable verification status line.
    #[must_use]
    pub(crate) fn status_line(&self) -> String {
        match self {
            Self::Released { tag, commit } => {
                format!("verified: released {tag} ({commit})")
            }
            Self::Edge {
                commit,
                release_tag,
            } => format!("verified: rolling edge ({commit}) — not yet released as {release_tag}"),
            Self::DangerZone { commit } => {
                format!("verified: rolling danger-zone ({commit}) — unverified hourly build")
            }
            Self::Unverified {
                commit,
                release_tag,
            } => format!(
                "unverified: commit {commit} does not match {release_tag}, edge, or danger-zone"
            ),
            Self::MissingCommit => "unverified: binary carries no embedded build commit".to_owned(),
        }
    }
}

/// Compare an embedded commit SHA against origin release tag and rolling channel SHAs.
#[must_use]
pub(crate) fn classify_verification(
    embedded_commit: Option<&str>,
    refs: &OriginVerificationRefs,
) -> VerificationOutcome {
    let Some(commit) = embedded_commit
        .map(str::trim)
        .filter(|value| !value.is_empty())
    else {
        return VerificationOutcome::MissingCommit;
    };
    if refs
        .release_tag_commit
        .as_deref()
        .is_some_and(|sha| sha.eq_ignore_ascii_case(commit))
    {
        return VerificationOutcome::Released {
            tag: refs.release_tag.clone(),
            commit: commit.to_owned(),
        };
    }
    if refs
        .edge_commit
        .as_deref()
        .is_some_and(|sha| sha.eq_ignore_ascii_case(commit))
    {
        return VerificationOutcome::Edge {
            commit: commit.to_owned(),
            release_tag: refs.release_tag.clone(),
        };
    }
    if refs
        .danger_zone_commit
        .as_deref()
        .is_some_and(|sha| sha.eq_ignore_ascii_case(commit))
    {
        return VerificationOutcome::DangerZone {
            commit: commit.to_owned(),
        };
    }
    VerificationOutcome::Unverified {
        commit: commit.to_owned(),
        release_tag: refs.release_tag.clone(),
    }
}

#[derive(Deserialize)]
struct GitRefResponse {
    object: GitRefObject,
}

#[derive(Deserialize)]
struct GitRefObject {
    #[serde(rename = "type")]
    kind: String,
    sha: String,
    url: Option<String>,
}

#[derive(Deserialize)]
struct AnnotatedTagResponse {
    object: GitRefObject,
}

#[derive(Deserialize)]
struct ChannelManifest {
    sha: Option<String>,
}

/// Parse a GitHub `git/ref/tags/...` payload, returning either the commit SHA or the annotated tag URL.
pub(crate) fn parse_git_ref_target(
    bytes: &[u8],
) -> Result<(Option<String>, Option<String>), String> {
    let parsed: GitRefResponse =
        serde_json::from_slice(bytes).map_err(|err| format!("invalid git ref JSON: {err}"))?;
    if parsed.object.kind == "commit" {
        return Ok((Some(parsed.object.sha), None));
    }
    if parsed.object.kind == "tag" {
        return Ok((None, parsed.object.url));
    }
    Ok((None, None))
}

/// Parse a rolling channel manifest (`edge.json` or `danger-zone.json`) for its commit SHA.
pub(crate) fn parse_channel_manifest_sha(bytes: &[u8]) -> Result<Option<String>, String> {
    let parsed: ChannelManifest =
        serde_json::from_slice(bytes).map_err(|err| format!("invalid channel manifest: {err}"))?;
    Ok(parsed
        .sha
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty()))
}

fn fetch_tag_commit(tag: &str) -> Result<Option<String>, String> {
    let url = format!("{ORIGIN_TAG_API_BASE}/{tag}");
    let bytes = match update::fetch_location(&url) {
        Ok(bytes) => bytes,
        Err(err) if err.message.contains("404") => return Ok(None),
        Err(err) => return Err(err.message),
    };
    let (commit, tag_url) = parse_git_ref_target(&bytes)?;
    if commit.is_some() {
        return Ok(commit);
    }
    let Some(peel_url) = tag_url else {
        return Ok(None);
    };
    let tag_bytes = update::fetch_location(&peel_url).map_err(|err| err.message)?;
    let parsed: AnnotatedTagResponse =
        serde_json::from_slice(&tag_bytes).map_err(|err| format!("invalid tag JSON: {err}"))?;
    Ok((parsed.object.kind == "commit").then_some(parsed.object.sha))
}

fn fetch_channel_sha(tag: &str, manifest: &str) -> Result<Option<String>, String> {
    let url = format!("{RELEASES_DOWNLOAD_BASE}/{tag}/{manifest}");
    let bytes = match update::fetch_location(&url) {
        Ok(bytes) => bytes,
        Err(err) if err.message.contains("404") => return Ok(None),
        Err(err) => return Err(err.message),
    };
    parse_channel_manifest_sha(&bytes)
}

fn short_sha(commit: &str) -> &str {
    commit.get(..10).unwrap_or(commit)
}

/// Print version output, optionally verifying the embedded commit against origin tags and channels.
pub(crate) fn cmd_version(verify: bool) {
    let display = runtime_display_version();
    if !verify {
        println!("faber {display}");
        return;
    }

    let base_version = env!("CARGO_PKG_VERSION");
    let release_tag = format!("faber/v{base_version}");
    let embedded = update::current_build_commit();
    match embedded.as_deref() {
        Some(commit) => println!("faber {display} ({})", short_sha(commit)),
        None => println!("faber {display} (unknown commit)"),
    }

    if embedded.is_none() {
        let outcome = VerificationOutcome::MissingCommit;
        println!("{}", outcome.status_line());
        std::process::exit(outcome.exit_code());
    }

    let mut errors = Vec::new();
    let release_tag_commit = match fetch_tag_commit(&release_tag) {
        Ok(sha) => sha,
        Err(err) => {
            errors.push(err);
            None
        }
    };
    let edge_commit = match fetch_channel_sha("faber-edge", "edge.json") {
        Ok(sha) => sha,
        Err(err) => {
            errors.push(err);
            None
        }
    };
    let danger_zone_commit = match fetch_channel_sha("faber-danger-zone", "danger-zone.json") {
        Ok(sha) => sha,
        Err(err) => {
            errors.push(err);
            None
        }
    };

    if errors.len() == 3 {
        eprintln!("error: failed to reach origin refs: {}", errors.join("; "));
        std::process::exit(2);
    }

    let refs = OriginVerificationRefs {
        release_tag,
        release_tag_commit,
        edge_commit,
        danger_zone_commit,
    };
    let outcome = classify_verification(embedded.as_deref(), &refs);
    println!("{}", outcome.status_line());
    if outcome.exit_code() != 0 {
        std::process::exit(outcome.exit_code());
    }
}
