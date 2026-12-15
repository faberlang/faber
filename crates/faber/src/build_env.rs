//! Environment overrides for the runtime archives embedded by `build.rs`.
//!
//! The build script supplies a snapshot in `AmbientEnv`, clears the nested command's Rust flag
//! variables, and applies `nested_runtime_env` before launching Cargo. This module only constructs
//! strings: it neither reads the process environment nor starts a build. Tests in
//! `build_env_test.rs` use the same implementation through the library target.
//!
//! Only path remaps cross the Rust flag boundary; unrelated outer-build flags must not affect
//! the separately built runtime. C flag overrides preserve inherited settings and append matching
//! prefix maps. Missing or malformed remap flags are ignored, not diagnosed; an empty override
//! list means to leave the remaining inherited environment alone.

use std::fmt::Write as _;

/// The ambient environment values the nested env is derived from.
#[derive(Default)]
pub(crate) struct AmbientEnv {
    /// `CARGO_ENCODED_RUSTFLAGS`, separated by U+001F. Even `Some("")` takes precedence over
    /// `rustflags`; this is Cargo's effective outer-build flag stream.
    pub encoded_rustflags: Option<String>,
    /// Whitespace-split `RUSTFLAGS`, consulted only when the encoded form is `None`.
    pub rustflags: Option<String>,
    /// Inherited `CFLAGS`; surrounding whitespace is trimmed when constructing an override.
    pub cflags: Option<String>,
    /// Inherited `TARGET_CFLAGS`, preserved independently of `cflags`.
    pub target_cflags: Option<String>,
}

/// Extract the outer build's `--remap-path-prefix=OLD=NEW` pairs in encounter order.
///
/// Cargo exposes effective flags to build scripts through `CARGO_ENCODED_RUSTFLAGS`; this wins
/// whenever present, including an empty value. Its U+001F separators preserve spaces within one
/// flag. Only when it is absent does the whitespace-split `RUSTFLAGS` fallback apply; that fallback
/// does not interpret shell quotes.
///
/// Both `--remap-path-prefix=X=Y` and `--remap-path-prefix X=Y` are recognized. Values split at
/// their first `=`; empty sides and repeated mappings are preserved without path validation.
/// Unrelated flags and remap spellings without a value containing `=` are ignored. No matches
/// produce an empty vector; no environment is mutated.
pub(crate) fn outer_remap_pairs(ambient: &AmbientEnv) -> Vec<(String, String)> {
    let outer: Vec<String> = if let Some(encoded) = &ambient.encoded_rustflags {
        encoded
            .split('\u{1f}')
            .filter(|flag| !flag.is_empty())
            .map(str::to_string)
            .collect()
    } else if let Some(rustflags) = &ambient.rustflags {
        rustflags.split_whitespace().map(str::to_string).collect()
    } else {
        Vec::new()
    };
    let mut remaps = Vec::new();
    let mut flags = outer.iter().peekable();
    while let Some(flag) = flags.next() {
        if let Some(value) = flag
            .strip_prefix("--remap-path-prefix=")
            .and_then(|value| value.split_once('='))
        {
            remaps.push((value.0.to_string(), value.1.to_string()));
        } else if flag == "--remap-path-prefix"
            && let Some(value) = flags.peek().and_then(|next| next.split_once('='))
        {
            remaps.push((value.0.to_string(), value.1.to_string()));
        }
    }
    remaps
}

/// Construct overrides for a nested runtime-archive build, without applying them.
///
/// The caller must remove `RUSTFLAGS` and `CARGO_ENCODED_RUSTFLAGS` from the nested command first.
/// Other Rust flags belong to the outer build, but path remaps must survive because the archive
/// is embedded byte-for-byte in the shipped binary. Otherwise runtime panic locations or native
/// debug information can disclose the build's source paths.
///
/// When remaps exist, returns exactly three entries in order: `CARGO_ENCODED_RUSTFLAGS` containing
/// only remaps, then `CFLAGS` and `TARGET_CFLAGS` containing their inherited values followed by
/// `-fdebug-prefix-map` and `-ffile-prefix-map` options. Rust flags use U+001F separators. The C
/// options are space-joined without quoting; preservation of whitespace-containing paths through
/// downstream C build scripts is not verified here.
///
/// With no remaps this returns an empty vector, not a request to clear C flags: the command keeps
/// its inherited C environment. This function does not validate compiler support for these flags.
pub(crate) fn nested_runtime_env(ambient: &AmbientEnv) -> Vec<(String, String)> {
    let remaps = outer_remap_pairs(ambient);
    if remaps.is_empty() {
        return Vec::new();
    }
    let mut encoded_flags = Vec::new();
    let mut maps = String::new();
    for (old, new) in &remaps {
        encoded_flags.push(format!("--remap-path-prefix={old}={new}"));
        if !maps.is_empty() {
            maps.push(' ');
        }
        write!(&mut maps, "-fdebug-prefix-map={old}={new}").ok();
        write!(&mut maps, " -ffile-prefix-map={old}={new}").ok();
    }
    let with_inherited = |inherited: Option<&String>| {
        let mut flags = inherited
            .map(String::as_str)
            .unwrap_or_default()
            .trim()
            .to_string();
        if !flags.is_empty() && !maps.is_empty() {
            flags.push(' ');
        }
        flags.push_str(&maps);
        flags
    };
    vec![
        (
            "CARGO_ENCODED_RUSTFLAGS".to_string(),
            encoded_flags.join("\u{1f}"),
        ),
        (
            "CFLAGS".to_string(),
            with_inherited(ambient.cflags.as_ref()),
        ),
        (
            "TARGET_CFLAGS".to_string(),
            with_inherited(ambient.target_cflags.as_ref()),
        ),
    ]
}

/// Provisional placeholder digest committed on a release branch before the launcher binary is
/// built and pinned. A manifest carrying this digest is an unreleased candidate, not a shipped
/// release.
const PROVISIONAL_LAUNCHER_DIGEST: &str =
    "sha256:0000000000000000000000000000000000000000000000000000000000000000";

/// Compute the user-facing display version (`<version>` or `<version>+edge`).
///
/// An explicit `channel_override` (`FABER_BUILD_CHANNEL`) takes precedence when non-empty:
/// - `"edge"` (case-insensitive) appends `+edge` (or `.edge` if build metadata already exists).
/// - `"stable"` or `"release"` (case-insensitive) keeps `pkg_version` verbatim.
///
/// Without an explicit override, compares `head_commit` against `shipped_release_commit` (resolved
/// from the `faber/v<pkg_version>` git tag, or from a pinned `release-manifest.yaml` when the tag
/// is absent in a partial clone):
/// - When `shipped_release_commit` is known and differs from `head_commit`, returns `<version>+edge`.
/// - Otherwise (cutting an unreleased version before its tag exists, rebuilding the exact tagged
///   release commit, or building outside git), returns `pkg_version` verbatim.
pub(crate) fn resolve_display_version(
    pkg_version: &str,
    channel_override: Option<&str>,
    head_commit: Option<&str>,
    shipped_release_commit: Option<&str>,
) -> String {
    let channel = channel_override
        .map(str::trim)
        .filter(|value| !value.is_empty());
    let is_edge = match channel {
        Some(value) if value.eq_ignore_ascii_case("edge") => true,
        Some(value)
            if value.eq_ignore_ascii_case("stable") || value.eq_ignore_ascii_case("release") =>
        {
            false
        }
        _ => match (
            head_commit.map(str::trim).filter(|value| !value.is_empty()),
            shipped_release_commit
                .map(str::trim)
                .filter(|value| !value.is_empty()),
        ) {
            (Some(head), Some(release)) => head != release,
            _ => false,
        },
    };
    if !is_edge {
        return pkg_version.to_owned();
    }
    if let Some((_, build)) = pkg_version.split_once('+') {
        if build.split('.').any(|part| part == "edge") {
            return pkg_version.to_owned();
        }
        return format!("{pkg_version}.edge");
    }
    format!("{pkg_version}+edge")
}

/// Return `true` when `release-manifest.yaml` declares `pkg_version` as its `releaseIntent.version`
/// and already carries a non-provisional `sha256:` launcher pack digest.
///
/// WHY: Persistent CI/dev lanes fetch `origin/main` without `--tags`, so a clone can sit hundreds
/// of commits past `faber/vX.Y.Z` without that tag in `.git/refs/tags`. A pinned launcher digest
/// in `release-manifest.yaml` proves `X.Y.Z` already shipped, whereas a `release/vX.Y.Z` branch
/// being built before publication still holds the all-zero provisional digest.
pub(crate) fn release_manifest_is_pinned_for_version(
    manifest_text: &str,
    pkg_version: &str,
) -> bool {
    let mut section = "";
    let mut in_packs = false;
    let mut in_launcher_pack = false;
    let mut version_matches = false;
    let mut launcher_digest_pinned = false;

    for raw_line in manifest_text.lines() {
        let line = raw_line.trim_end();
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = line.len() - line.trim_start_matches(' ').len();
        if indent == 0 {
            section = trimmed.strip_suffix(':').unwrap_or("");
            in_packs = false;
            in_launcher_pack = false;
            continue;
        }
        if section == "releaseIntent" && indent == 2 {
            if let Some(value) = trimmed.strip_prefix("version:") {
                version_matches = strip_yaml_scalar(value) == pkg_version;
            }
            continue;
        }
        if section == "pinnedInputs" {
            if indent == 2 {
                in_packs = trimmed == "packs:";
                in_launcher_pack = false;
                continue;
            }
            if !in_packs {
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("- ") {
                in_launcher_pack = rest
                    .strip_prefix("name:")
                    .is_some_and(|value| strip_yaml_scalar(value) == "launcher");
            } else if in_launcher_pack && let Some(value) = trimmed.strip_prefix("digest:") {
                let digest = strip_yaml_scalar(value);
                launcher_digest_pinned = is_pinned_sha256_digest(digest);
            }
        }
    }
    version_matches && launcher_digest_pinned
}

fn strip_yaml_scalar(raw: &str) -> &str {
    let trimmed = raw.trim();
    trimmed
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .or_else(|| {
            trimmed
                .strip_prefix('\'')
                .and_then(|s| s.strip_suffix('\''))
        })
        .unwrap_or(trimmed)
}

fn is_pinned_sha256_digest(digest: &str) -> bool {
    if digest == PROVISIONAL_LAUNCHER_DIGEST {
        return false;
    }
    digest
        .strip_prefix("sha256:")
        .is_some_and(|hex| hex.len() == 64 && hex.bytes().all(|byte| byte.is_ascii_hexdigit()))
}
