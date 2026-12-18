//! Scoped `@owner/package[@ver]` release resolution, compatibility filtering, and versioned
//! installation for external emitters and version-aware libraries.
//!
//! Resolution prefers static per-package catalogs hosted in `<owner>/releases`
//! (`https://github.com/<owner>/releases/releases/download/catalog/<package>.json`) so official
//! packages built from private source repositories install without GitHub API calls or tokens.
//! When the static catalog returns 404, resolution falls back to `<owner>/<package>` GitHub
//! Releases carrying `*.identity.json` assets, and finally to pure-source installation when the
//! repository publishes no identity-backed releases.
//!
//! Activated artifacts mirror `~/.faber/bin/faber`'s versioned + relative-symlink layout:
//!
//! ```text
//! ~/.faber/emitters/faber-emit-<target>-<version>
//! ~/.faber/emitters/faber-emit-<target> -> faber-emit-<target>-<version>
//! ~/.faber/devices/faber-device-<target>-<version>
//! ~/.faber/devices/faber-device-<target> -> faber-device-<target>-<version>
//! ~/.faber/libraries/@<owner>/<package>-<version>/
//! ~/.faber/libraries/@<owner>/<package> -> <package>-<version>
//! ~/.faber/packages/<owner>/<package>.toml
//! ```
//!
//! Active `~/.faber/development-links/` overrides and unmanaged files are never replaced.

#[cfg(test)]
#[path = "release_registry_test.rs"]
mod tests;

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};

use handroll::Sha256;
#[cfg(unix)]
use handroll::sha256_hex;
use semver::{Version, VersionReq};
use serde::{Deserialize, Serialize};

use super::github_install::GithubSpec;
use super::local_install::BUILTIN_TARGETS;

/// Executable suffix on the current platform (`".exe"` on Windows, `""` on Unix).
const EXE_SUFFIX: &str = std::env::consts::EXE_SUFFIX;

fn strip_exe_suffix(name: &str) -> &str {
    if !EXE_SUFFIX.is_empty() && name.len() >= EXE_SUFFIX.len() {
        let split = name.len() - EXE_SUFFIX.len();
        if let Some(tail) = name.get(split..)
            && tail.eq_ignore_ascii_case(EXE_SUFFIX)
            && let Some(stem) = name.get(..split)
        {
            return stem;
        }
    }
    name
}

fn emitter_active_name(target: &str) -> String {
    format!("faber-emit-{target}{EXE_SUFFIX}")
}

fn emitter_versioned_name(target: &str, version: &str) -> String {
    format!("faber-emit-{target}-{version}{EXE_SUFFIX}")
}

fn device_active_name(target: &str) -> String {
    format!("faber-device-{target}{EXE_SUFFIX}")
}

fn device_versioned_name(target: &str, version: &str) -> String {
    format!("faber-device-{target}-{version}{EXE_SUFFIX}")
}

/// Supported catalog and identity schema version.
pub const SCHEMA_VERSION: u32 = 1;
/// Supported external emitter plugin protocol version.
pub const PROTOCOL_VERSION: u32 = 1;
/// Maximum buffered HTTP response size (256 MiB, matching `faber update`).
const MAX_DOWNLOAD_BYTES: usize = 256 << 20;
/// Maximum decompressed bytes accepted from a release archive (256 MiB).
const MAX_EXTRACTED_BYTES: u64 = 256 << 20;
/// Maximum number of tar entries accepted from a library archive.
const MAX_ARCHIVE_ENTRIES: usize = 20_000;
/// Maximum directory depth accepted in a library archive.
const MAX_ARCHIVE_DEPTH: usize = 64;
/// Maximum number of GitHub Releases API pages inspected during fallback discovery.
const MAX_RELEASE_PAGES: usize = 5;
/// Maximum number of release identity receipts inspected during fallback discovery.
const MAX_FALLBACK_IDENTITIES: usize = 20;

/// Parsed scoped package specifier (`@<owner>/<package>[@<semver>]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScopedSpec {
    /// Repository or organization owner (e.g. `faberlang`).
    pub owner: String,
    /// Package name within the scope (e.g. `faber-emit-rust` or `gradus`).
    pub package: String,
    /// Optional explicit semver pin requested via `@<version>`.
    pub version: Option<Version>,
}

impl ScopedSpec {
    /// Return whether `input` uses the leading-`@` scoped package syntax.
    #[must_use]
    pub fn is_scoped(input: &str) -> bool {
        input.starts_with('@')
    }

    /// Parse `@<owner>/<package>` or `@<owner>/<package>@<semver>`.
    ///
    /// # Errors
    /// Returns an error if the syntax, owner/package characters, or semver version are invalid.
    pub fn parse(input: &str) -> Result<Self, String> {
        let Some(rest) = input.strip_prefix('@') else {
            return Err(
                "scoped package must start with `@` (expected `@owner/package[@version]`)"
                    .to_owned(),
            );
        };
        let (path, version) = match rest.split_once('@') {
            Some((path, raw_ver)) => {
                if raw_ver.is_empty() || raw_ver.contains('@') {
                    return Err(format!(
                        "invalid version in scoped package `{input}`; expected `@owner/package@<semver>`"
                    ));
                }
                let parsed = Version::parse(raw_ver).map_err(|err| {
                    format!(
                        "invalid version `{raw_ver}` in `{input}`: expected semver (e.g. 1.0.0): {err}"
                    )
                })?;
                (path, Some(parsed))
            }
            None => (rest, None),
        };
        let mut parts = path.split('/');
        let owner = parts.next().unwrap_or_default();
        let package = parts.next().unwrap_or_default();
        if parts.next().is_some() || !valid_repo_segment(owner) || !valid_repo_segment(package) {
            return Err(format!(
                "invalid scoped package `{input}`; expected `@owner/package[@version]`"
            ));
        }
        Ok(Self {
            owner: owner.to_owned(),
            package: package.to_owned(),
            version,
        })
    }

    /// Canonical scoped identifier (`@<owner>/<package>`), without any `@version` pin.
    #[must_use]
    pub fn canonical_name(&self) -> String {
        format!("@{}/{}", self.owner, self.package)
    }

    /// Static catalog URL for this package, using `base_url` when a local/HTTP mirror is supplied.
    #[must_use]
    pub fn catalog_url(&self, base_url: Option<&str>) -> String {
        match base_url {
            Some(base) => format!(
                "{}/catalog/{}.json",
                base.trim_end_matches('/'),
                self.package
            ),
            None => format!(
                "https://github.com/{}/releases/releases/download/catalog/{}.json",
                self.owner, self.package
            ),
        }
    }

    /// Download base URL (`<base>/<tag>/<asset>`) for releases indexed in `<owner>/releases`.
    #[must_use]
    pub fn catalog_download_base(&self, base_url: Option<&str>) -> String {
        match base_url {
            Some(base) => base.trim_end_matches('/').to_owned(),
            None => format!(
                "https://github.com/{}/releases/releases/download",
                self.owner
            ),
        }
    }

    /// GitHub Releases API page URL for `<owner>/<package>` fallback resolution.
    #[must_use]
    pub fn repo_releases_api(&self, page: usize) -> String {
        format!(
            "https://api.github.com/repos/{}/{}/releases?per_page=100&page={page}",
            self.owner, self.package
        )
    }

    /// Download base URL (`<base>/<tag>/<asset>`) for releases hosted on `<owner>/<package>`.
    #[must_use]
    pub fn repo_download_base(&self) -> String {
        format!(
            "https://github.com/{}/{}/releases/download",
            self.owner, self.package
        )
    }

    /// Convert to a [`GithubSpec`] for pure-source fallback when no release artifacts exist.
    #[must_use]
    pub fn as_github_spec(&self) -> GithubSpec {
        GithubSpec {
            owner: self.owner.clone(),
            repo: self.package.clone(),
            member: None,
            reference: self.version.as_ref().map(|ver| format!("v{ver}")),
        }
    }
}

/// Expected IR wire schema versions of a `faber` compiler binary, when known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaberSchemas {
    /// Expected HIR wire schema version (`radix_hir_fhir::SCHEMA_VERSION`).
    pub hir: u32,
    /// Expected single-file MIR wire schema version (`radix_mir::sexp::SCHEMA_VERSION`).
    pub mir: u32,
    /// Expected package MIR wire schema version (`radix_mir::sexp::serde_codec::ARENA_SCHEMA_VERSION`).
    pub package_mir: u32,
    /// Expected KIR wire schema version when KIR is enabled in this `faber` build.
    pub kir: Option<u32>,
    /// AIR codec schema when known; absent means unknown.
    pub air: Option<u32>,
    /// Whether this compiler can prepare AIR.
    pub air_available: Option<bool>,
    /// Expected LIR wire schema version when LIR is enabled in this `faber` build.
    pub lir: Option<u32>,
}

/// Active `faber` compiler version and IR schema compatibility surface.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FaberCompatibility {
    /// Active `faber` semver version (e.g. `1.35.0`).
    pub version: Version,
    /// Supported external emitter protocol major version (`1`).
    pub protocol_version: u32,
    /// Expected IR wire schema versions when known; `None` degrades to version/protocol matching
    /// for legacy tiers, but leaves AIR compatibility unconfirmed.
    pub schemas: Option<FaberSchemas>,
}

impl FaberCompatibility {
    /// Construct the compatibility surface for the currently running `faber` binary.
    ///
    /// # Errors
    /// Returns an error if the embedded `CARGO_PKG_VERSION` is not valid semver.
    pub fn current() -> Result<Self, String> {
        let version = Version::parse(env!("CARGO_PKG_VERSION"))
            .map_err(|err| format!("invalid running faber version: {err}"))?;
        let mir = u32::try_from(radix_mir::sexp::SCHEMA_VERSION).unwrap_or(u32::MAX);
        let package_mir =
            u32::try_from(radix_mir::sexp::serde_codec::ARENA_SCHEMA_VERSION).unwrap_or(u32::MAX);
        #[cfg(feature = "kir")]
        let kir = Some(u32::try_from(radix_kir::program_codec::SCHEMA_VERSION).unwrap_or(u32::MAX));
        #[cfg(not(feature = "kir"))]
        let kir = None;
        #[cfg(feature = "lir")]
        let lir = Some(u32::try_from(radix_lir::sexp::SCHEMA_VERSION).unwrap_or(u32::MAX));
        #[cfg(not(feature = "lir"))]
        let lir = None;
        Ok(Self {
            version,
            protocol_version: PROTOCOL_VERSION,
            schemas: Some(FaberSchemas {
                hir: radix_hir_fhir::SCHEMA_VERSION,
                mir,
                package_mir,
                kir,
                lir,
                air: radix::services::air_validation::AVAILABLE
                    .then_some(radix::services::air_validation::SCHEMA),
                air_available: Some(radix::services::air_validation::AVAILABLE),
            }),
        })
    }

    /// Construct an explicit compatibility surface (for Phase 3 syncing or tests).
    #[must_use]
    pub fn new(
        version: Version,
        hir_schema: u32,
        mir_schema: u32,
        package_mir_schema: u32,
        kir_schema: Option<u32>,
    ) -> Self {
        Self {
            version,
            protocol_version: PROTOCOL_VERSION,
            schemas: Some(FaberSchemas {
                hir: hir_schema,
                mir: mir_schema,
                package_mir: package_mir_schema,
                kir: kir_schema,
                lir: None,
                air: None,
                air_available: None,
            }),
        }
    }

    /// Set the expected LIR wire schema version when known.
    #[must_use]
    pub fn with_lir_schema(mut self, lir_schema: Option<u32>) -> Self {
        if let Some(schemas) = &mut self.schemas {
            schemas.lir = lir_schema;
        }
        self
    }

    /// Set the AIR codec schema and independent preparation capability.
    #[must_use]
    pub fn with_air(mut self, schema: Option<u32>, available: Option<bool>) -> Self {
        if let Some(schemas) = &mut self.schemas {
            schemas.air = schema;
            schemas.air_available = available;
        }
        self
    }

    /// Construct a version-only compatibility surface for an older `faber` binary whose exact
    /// IR wire schema versions could not be probed.
    ///
    /// Compatibility checks still enforce major alignment, `faber` semver range, protocol version,
    /// and valid IR tier names without assuming the running updater binary's schemas. AIR readers
    /// remain unconfirmed until both schema and preparation support are known.
    #[must_use]
    pub fn version_only(version: Version) -> Self {
        Self {
            version,
            protocol_version: PROTOCOL_VERSION,
            schemas: None,
        }
    }

    /// Override the expected emitter protocol version.
    #[must_use]
    pub fn with_protocol_version(mut self, protocol_version: u32) -> Self {
        self.protocol_version = protocol_version;
        self
    }

    /// Human-readable summary of the active `faber` version and schemas for diagnostics.
    #[must_use]
    pub fn summary(&self) -> String {
        match self.schemas {
            Some(schemas) => {
                let kir = match schemas.kir {
                    Some(version) => version.to_string(),
                    None => "unavailable".to_owned(),
                };
                let air = match (schemas.air, schemas.air_available) {
                    (_, Some(false)) => "unavailable".to_owned(),
                    (Some(version), Some(true)) => version.to_string(),
                    _ => "unconfirmed".to_owned(),
                };
                let lir = match schemas.lir {
                    Some(version) => version.to_string(),
                    None => "unavailable".to_owned(),
                };
                format!(
                    "faber {} (protocol {}, hir={}, mir={}/{}, kir={}, lir={}, air={})",
                    self.version,
                    self.protocol_version,
                    schemas.hir,
                    schemas.mir,
                    schemas.package_mir,
                    kir,
                    lir,
                    air
                )
            }
            None => format!(
                "faber {} (protocol {}, schemas=unprobed)",
                self.version, self.protocol_version
            ),
        }
    }

    /// Validate a single tier's schema version against this `faber` build.
    ///
    /// # Errors
    /// Returns a diagnostic describing the schema mismatch or unknown tier.
    pub fn check_schema(&self, tier: &str, schema: u32) -> Result<(), String> {
        let Some(schemas) = self.schemas else {
            return match tier {
                "hir" | "mir" | "kir" | "lir" => Ok(()),
                "air" => Err("AIR compatibility is unconfirmed".to_owned()),
                other => Err(format!("unknown IR tier `{other}`")),
            };
        };
        match tier {
            "air" => match (schemas.air, schemas.air_available) {
                (_, Some(false)) => {
                    Err("AIR preparation is unavailable in this faber build".to_owned())
                }
                (Some(expected), Some(true)) if schema == expected => Ok(()),
                (Some(expected), Some(true)) => {
                    Err(format!("air schema {schema} != active {expected}"))
                }
                _ => Err("AIR compatibility is unconfirmed".to_owned()),
            },
            "hir" if schema == schemas.hir => Ok(()),
            "hir" => Err(format!("hir schema {schema} != active {}", schemas.hir)),
            "mir" if schema == schemas.mir || schema == schemas.package_mir => Ok(()),
            "mir" => Err(format!(
                "mir schema {schema} != active {}/{}",
                schemas.mir, schemas.package_mir
            )),
            "kir" => match schemas.kir {
                Some(expected) if schema == expected => Ok(()),
                Some(expected) => Err(format!("kir schema {schema} != active {expected}")),
                None => Err(format!(
                    "kir schema {schema} requested but KIR is unavailable in this faber build"
                )),
            },
            "lir" => match schemas.lir {
                Some(expected) if schema == expected => Ok(()),
                Some(expected) => Err(format!("lir schema {schema} != active {expected}")),
                None => Err(format!(
                    "lir schema {schema} requested but LIR is unavailable in this faber build"
                )),
            },
            other => Err(format!("unknown IR tier `{other}`")),
        }
    }
}

/// Package role declared in a release catalog and `.identity.json` receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PackageRole {
    /// External `faber-emit-<target>` executable installed under `~/.faber/emitters/`.
    Emitter,
    /// External `faber-device-<target>` executable installed under `~/.faber/devices/`.
    Device,
    /// Versioned library snapshot installed under `~/.faber/libraries/`.
    Library,
}

impl PackageRole {
    /// Canonical lowercase role label.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Emitter => "emitter",
            Self::Device => "device",
            Self::Library => "library",
        }
    }
}

/// Where a scoped release package was resolved from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ReleaseOrigin {
    /// Static catalog in `<owner>/releases`.
    Catalog,
    /// GitHub Releases on `<owner>/<package>` carrying `*.identity.json` assets.
    GithubReleases,
}

/// Static per-package catalog document (`catalog/<package>.json`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Catalog {
    /// Must equal `1`.
    #[serde(rename = "schemaVersion")]
    pub schema_version: u32,
    /// Canonical scoped package name (`@<owner>/<package>`).
    pub package: String,
    /// Component basename (e.g. `faber-emit-rust` or `gradus`).
    pub component: String,
    /// Declared package role (`emitter` or `library`).
    pub role: PackageRole,
    /// Emitter target name (required for `emitter` role, e.g. `rust`).
    #[serde(default)]
    pub target: Option<String>,
    /// Optional library provider name (for `library` role, e.g. `gradus`).
    #[serde(default)]
    pub provider: Option<String>,
    /// Published releases for this package.
    pub releases: Vec<CatalogRelease>,
}

/// One release entry inside a [`Catalog`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogRelease {
    /// Semver version string (e.g. `1.0.0`).
    pub version: String,
    /// Release tag hosting the assets (e.g. `faber-emit-rust-v1.0.0`).
    pub tag: String,
    /// Package-declared compatible `faber` semver range (e.g. `>=1.35.0, <2.0.0`).
    pub faber: String,
    /// External emitter protocol version (required for `emitter` role).
    #[serde(default)]
    pub protocol_version: Option<u32>,
    /// Expected IR schema versions keyed by tier (`hir`, `mir`, `kir`).
    #[serde(default)]
    pub schema_versions: BTreeMap<String, u32>,
    /// Assets keyed by target triple (e.g. `aarch64-apple-darwin`) or `"any"`.
    pub assets: BTreeMap<String, CatalogAsset>,
}

/// Companion archive, checksum, and identity filenames for one target platform.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogAsset {
    /// Compressed archive filename (`.tar.gz`).
    pub archive: String,
    /// Companion checksum filename (`.tar.gz.sha256`).
    pub sha256: String,
    /// Companion provenance receipt filename (`.identity.json`).
    pub identity: String,
}

/// Provenance receipt `*.identity.json` published beside each release archive.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseIdentity {
    /// Must equal `1`.
    #[serde(rename = "schemaVersion")]
    pub schema_version: u32,
    /// Canonical scoped package name (`@<owner>/<package>`).
    pub package: String,
    /// Component basename (e.g. `faber-emit-rust` or `gradus`).
    pub component: String,
    /// Semver version string (e.g. `1.0.0`).
    pub version: String,
    /// Declared package role (`emitter` or `library`).
    pub role: PackageRole,
    /// Emitter target name (for `emitter` role).
    #[serde(default)]
    pub target: Option<String>,
    /// Library provider name (optional for `library` role).
    #[serde(default)]
    pub provider: Option<String>,
    /// Declared compatible `faber` semver range.
    pub faber: String,
    /// Emitter protocol version (required for `emitter` role).
    #[serde(default)]
    pub protocol_version: Option<u32>,
    /// Declared IR schema versions keyed by tier.
    #[serde(default)]
    pub schema_versions: BTreeMap<String, u32>,
    /// Git commit SHA the release artifact was built from.
    #[serde(default, alias = "sourceCommit")]
    pub commit: String,
    /// Platform triple (e.g. `aarch64-apple-darwin`) or `"any"`.
    pub target_triple: String,
    /// Archive filename described by this identity receipt.
    pub archive: String,
    /// Expected lowercase SHA-256 digest of the `.tar.gz` archive.
    #[serde(rename = "archiveSha256")]
    pub archive_sha256: String,
    /// Expected lowercase SHA-256 digest of the extracted binary (required for emitters).
    #[serde(default, rename = "binarySha256")]
    pub binary_sha256: Option<String>,
}

/// Local receipt recorded under `~/.faber/packages/<owner>/<package>.toml`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseReceipt {
    /// Receipt format version (`1`).
    pub schema_version: u32,
    /// Canonical scoped package identifier (`@<owner>/<package>`).
    pub package: String,
    /// Scope owner.
    pub owner: String,
    /// Package name within the scope.
    pub name: String,
    /// Component basename from the catalog/identity.
    pub component: String,
    /// Package role (`emitter` or `library`).
    pub role: PackageRole,
    /// Emitter target name when `role == PackageRole::Emitter`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    /// Library provider name when `role == PackageRole::Library`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    /// Currently active installed semver version.
    pub active_version: String,
    /// Discovery origin (`catalog` or `github-releases`).
    pub origin: ReleaseOrigin,
    /// Release repository (`<owner>/releases` or `<owner>/<package>`).
    pub release_repo: String,
    /// Active release tag.
    pub tag: String,
    /// Active release's declared `faber` compatibility range.
    pub faber: String,
    /// Active release's protocol version (for emitters).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protocol_version: Option<u32>,
    /// Active release's declared IR schema versions.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub schema_versions: BTreeMap<String, u32>,
    /// All versions currently installed on disk for this package (enables offline rollback/switch).
    #[serde(default)]
    pub installed_versions: Vec<InstalledVersionRecord>,
    /// Unix timestamp of the last install or activation.
    pub installed_at: u64,
}

impl ReleaseReceipt {
    /// Active symlink path inside `home` (`emitters/faber-emit-<target>`,
    /// `devices/faber-device-<target>`, or `libraries/@<owner>/<package>`).
    #[must_use]
    pub fn active_path(&self, home: &Path) -> Option<PathBuf> {
        match self.role {
            PackageRole::Emitter => self
                .target
                .as_deref()
                .map(|target| home.join("emitters").join(emitter_active_name(target))),
            PackageRole::Device => self
                .target
                .as_deref()
                .map(|target| home.join("devices").join(device_active_name(target))),
            PackageRole::Library => Some(
                home.join("libraries")
                    .join(format!("@{}", self.owner))
                    .join(&self.name),
            ),
        }
    }

    /// Versioned artifact path inside `home` for a specific installed semver version.
    #[must_use]
    pub fn versioned_path(&self, home: &Path, version: &str) -> Option<PathBuf> {
        match self.role {
            PackageRole::Emitter => self.target.as_deref().map(|target| {
                home.join("emitters")
                    .join(emitter_versioned_name(target, version))
            }),
            PackageRole::Device => self.target.as_deref().map(|target| {
                home.join("devices")
                    .join(device_versioned_name(target, version))
            }),
            PackageRole::Library => Some(
                home.join("libraries")
                    .join(format!("@{}", self.owner))
                    .join(format!("{}-{version}", self.name)),
            ),
        }
    }

    /// Relative symlink target basename for `version`.
    #[must_use]
    pub fn relative_target_name(&self, version: &str) -> Option<String> {
        match self.role {
            PackageRole::Emitter => self
                .target
                .as_deref()
                .map(|target| emitter_versioned_name(target, version)),
            PackageRole::Device => self
                .target
                .as_deref()
                .map(|target| device_versioned_name(target, version)),
            PackageRole::Library => Some(format!("{}-{version}", self.name)),
        }
    }

    /// Return whether `selector` matches this receipt (`@owner/pkg`, `pkg`, target, or provider).
    #[must_use]
    pub fn matches_selector(&self, selector: &str) -> bool {
        if selector == self.package || selector == self.name || selector == self.component {
            return true;
        }
        match self.role {
            PackageRole::Emitter => self.target.as_deref().is_some_and(|target| {
                selector == target || selector == format!("faber-emit-{target}")
            }),
            PackageRole::Device => self.target.as_deref().is_some_and(|target| {
                selector == target || selector == format!("faber-device-{target}")
            }),
            PackageRole::Library => self
                .provider
                .as_deref()
                .is_some_and(|provider| selector == provider),
        }
    }
}

/// Per-version metadata stored inside [`ReleaseReceipt::installed_versions`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledVersionRecord {
    /// Installed semver version string.
    pub version: String,
    /// Release tag this version came from.
    pub tag: String,
    /// Compatible `faber` semver range declared by this version.
    pub faber: String,
    /// Emitter protocol version (for emitters).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protocol_version: Option<u32>,
    /// Declared IR schema versions.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub schema_versions: BTreeMap<String, u32>,
    /// Source commit SHA from `.identity.json`, when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commit: Option<String>,
    /// Selected platform triple or `"any"`.
    pub target_triple: String,
    /// Verified archive SHA-256 hex digest.
    pub archive_sha256: String,
    /// Verified extracted binary SHA-256 hex digest (for emitters).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binary_sha256: Option<String>,
}

/// Transport error distinguishing missing resources (HTTP 404 / missing file) from hard failures.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FetchError {
    /// Resource does not exist (HTTP 404 or missing local mirror file).
    NotFound(String),
    /// Network, unexpected HTTP status, or size-limit error.
    Failed(String),
}

impl std::fmt::Display for FetchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotFound(message) | Self::Failed(message) => f.write_str(message),
        }
    }
}

/// Pluggable transport for fetching catalogs, GitHub Releases JSON, and release assets.
pub trait RegistryTransport {
    /// Fetch raw bytes from an HTTP(S) URL or local mirror file path.
    ///
    /// # Errors
    /// Returns [`FetchError::NotFound`] for HTTP 404 / missing files, or [`FetchError::Failed`].
    fn fetch_bytes(&mut self, url: &str) -> Result<Vec<u8>, FetchError>;
}

/// Default live transport using `faber_leaf::http::fetch` (plus local paths for mirror directories).
#[derive(Debug, Default)]
pub struct LiveTransport;

impl LiveTransport {
    /// Construct a live HTTP/local-mirror transport.
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl RegistryTransport for LiveTransport {
    fn fetch_bytes(&mut self, url: &str) -> Result<Vec<u8>, FetchError> {
        if !url.contains("://") {
            return fs::read(url).map_err(|err| {
                if err.kind() == std::io::ErrorKind::NotFound {
                    FetchError::NotFound(format!("not found: {url}"))
                } else {
                    FetchError::Failed(format!("cannot read {url}: {err}"))
                }
            });
        }
        let mut headers = vec![(
            "User-Agent".to_owned(),
            concat!("faber/", env!("CARGO_PKG_VERSION")).to_owned(),
        )];
        if url.starts_with("https://api.github.com/") {
            headers.push((
                "Accept".to_owned(),
                "application/vnd.github+json".to_owned(),
            ));
            if let Some(token) = ambient_github_token() {
                headers.push(("Authorization".to_owned(), format!("Bearer {token}")));
            }
        }
        let response = faber_leaf::http::fetch(url, &headers, MAX_DOWNLOAD_BYTES)
            .map_err(|err| FetchError::Failed(format!("cannot reach {url}: {err}")))?;
        if response.body.len() > MAX_DOWNLOAD_BYTES {
            return Err(FetchError::Failed(format!(
                "response from {url} exceeds size limit"
            )));
        }
        if response.status == 404 {
            return Err(FetchError::NotFound(format!("HTTP 404 for {url}")));
        }
        if (200..300).contains(&response.status) {
            return Ok(response.body);
        }
        if response.status == 403 || response.status == 429 {
            return Err(FetchError::Failed(format!(
                "GitHub rate limit or authorization failure (HTTP {}) for {url}; set GITHUB_TOKEN or GH_TOKEN and retry",
                response.status
            )));
        }
        Err(FetchError::Failed(format!(
            "GET {url} failed with HTTP {}",
            response.status
        )))
    }
}

/// Optional ambient GitHub token used only on `api.github.com` requests.
fn ambient_github_token() -> Option<String> {
    ["GITHUB_TOKEN", "GH_TOKEN"].iter().find_map(|name| {
        std::env::var(name)
            .ok()
            .filter(|value| !value.is_empty() && value.bytes().all(|b| (0x21..=0x7e).contains(&b)))
    })
}

/// Resolved release selected for download and installation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedRelease {
    /// Original scoped package specifier.
    pub spec: ScopedSpec,
    /// Package role (`emitter` or `library`).
    pub role: PackageRole,
    /// Component name from catalog/identity.
    pub component: String,
    /// Emitter target name (when `role == PackageRole::Emitter`).
    pub target: Option<String>,
    /// Optional library provider hint from catalog/identity.
    pub provider: Option<String>,
    /// Discovery origin (`catalog` or `github-releases`).
    pub origin: ReleaseOrigin,
    /// Release repository (`<owner>/releases` or `<owner>/<package>`).
    pub release_repo: String,
    /// Base URL for `<download_base>/<tag>/<asset>` downloads.
    pub download_base: String,
    /// Selected release entry.
    pub release: CatalogRelease,
    /// Selected asset triple key (host triple or `"any"`).
    pub selected_triple: String,
    /// Selected companion archive/checksum/identity filenames.
    pub asset: CatalogAsset,
    /// Pre-fetched identity receipt when already downloaded during fallback discovery.
    pub prefetched_identity: Option<ReleaseIdentity>,
}

/// Outcome of resolving `@<owner>/<package>[@<ver>]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResolveOutcome {
    /// A compatible release artifact was selected.
    Release(Box<ResolvedRelease>),
    /// Neither a catalog nor identity-backed GitHub Releases exist; fall back to pure source.
    FallbackToSource(GithubSpec),
}

/// Options controlling scoped package installation, update, and sync.
#[derive(Clone, Copy, Debug, Default)]
pub struct InstallOptions<'a> {
    /// Allow replacing an existing managed installation owned by a different scoped package.
    pub force: bool,
    /// Host target triple override (`None` uses [`host_triple`]).
    pub host_triple: Option<&'a str>,
    /// Optional base URL or local directory mirror (`<base>/catalog/<pkg>.json`, `<base>/<tag>/<asset>`).
    pub base_url: Option<&'a str>,
}

/// Summary returned after activating or reusing a scoped release installation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstallSummary {
    /// Canonical scoped name (`@<owner>/<package>`).
    pub package: String,
    /// Package role (`emitter` or `library`).
    pub role: PackageRole,
    /// Activated semver version string.
    pub version: String,
    /// Previously active version when updating or switching versions.
    pub previous_version: Option<String>,
    /// Active symlink path inside `~/.faber/`.
    pub active_path: PathBuf,
    /// Concrete versioned binary or directory path inside `~/.faber/`.
    pub versioned_path: PathBuf,
    /// True when the versioned artifact was already installed on disk and reused without downloading.
    pub reused_local: bool,
}

/// Outcome of [`install_scoped`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScopedInstallOutcome {
    /// Installed or activated a release artifact.
    Installed(InstallSummary),
    /// No release catalog or identity-backed releases exist; caller may fall back to source install.
    FallbackToSource(GithubSpec),
}

/// Per-package verdict returned by [`sync_installed_packages_for_faber`] (used by Phase 3 `faber update`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PackageSyncStatus {
    /// Already active at a compatible version.
    UpToDate { version: String },
    /// Flipped symlink to an already-installed compatible local version without downloading.
    SwitchedLocal { from: String, to: String },
    /// Downloaded, verified, and activated a new compatible version.
    Updated { from: String, to: String },
    /// Downloaded, verified, and activated a newly requested package (e.g. `--with-emitters`).
    Installed { version: String },
    /// Skipped because a local development link is active for this target.
    SkippedDevLink { target: String },
    /// Could not resolve or activate a compatible release; previous installation kept intact.
    Failed { reason: String },
}

/// Sync result for one installed scoped package.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackageSyncReport {
    /// Canonical scoped package identifier (`@<owner>/<package>`).
    pub package: String,
    /// Sync verdict.
    pub status: PackageSyncStatus,
}

/// Map the running OS/architecture to a published target triple.
#[must_use]
pub fn host_triple() -> Option<&'static str> {
    match (std::env::consts::ARCH, std::env::consts::OS) {
        ("aarch64", "macos") => Some("aarch64-apple-darwin"),
        ("x86_64", "macos") => Some("x86_64-apple-darwin"),
        ("aarch64", "linux") => Some("aarch64-unknown-linux-gnu"),
        ("x86_64", "linux") => Some("x86_64-unknown-linux-gnu"),
        ("x86_64", "windows") => Some("x86_64-pc-windows-msvc"),
        ("aarch64", "windows") => Some("aarch64-pc-windows-msvc"),
        _ => None,
    }
}

/// Validate a repository owner/name segment (no slashes, traversal, or control characters).
fn valid_repo_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment != "."
        && segment != ".."
        && !segment.contains("..")
        && segment
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
}

/// Validate an emitter target, library provider, or component identifier.
fn valid_identifier(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// Validate a single filename or tag component placed in a URL or filesystem path.
fn valid_asset_segment(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 255
        && value != "."
        && value != ".."
        && !value.contains('/')
        && !value.contains('\\')
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.+".contains(&b))
}

/// Validate a 64-character ASCII hex SHA-256 digest and normalize to lowercase.
///
/// # Errors
/// Returns an error if `raw` is not 64 hex characters.
pub fn parse_hex_digest(raw: &str, label: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.len() != 64 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("{label} is not a valid SHA-256 digest: {raw:?}"));
    }
    Ok(trimmed.to_ascii_lowercase())
}

/// Parse a `.sha256` companion file (`<hex>` or `<hex>  <filename>`) into lowercase hex.
///
/// # Errors
/// Returns an error when the bytes are not UTF-8, empty, or do not begin with 64 hex characters.
pub fn parse_checksum(bytes: &[u8]) -> Result<String, String> {
    let text = std::str::from_utf8(bytes)
        .map_err(|err| format!("checksum file is not valid UTF-8: {err}"))?;
    let token = text
        .split_whitespace()
        .next()
        .ok_or_else(|| "checksum file is empty".to_owned())?;
    parse_hex_digest(token, "checksum")
}

/// Check whether an emitter target has an active development link under `<home>/development-links/`.
#[must_use]
pub fn has_dev_link(home: &Path, target: &str) -> bool {
    if !valid_identifier(target) {
        return false;
    }
    let file = format!("faber-emit-{target}");
    let dev_links_dir = home.join("development-links");
    if fs::symlink_metadata(dev_links_dir.join(&file)).is_ok() {
        return true;
    }
    let active = home.join("emitters").join(&file);
    fs::read_link(&active).is_ok_and(|link_target| link_target.starts_with(&dev_links_dir))
}

/// Return whether `<home>/development-links/faber-device-<target>` is active.
#[must_use]
pub fn has_device_dev_link(home: &Path, target: &str) -> bool {
    if !valid_identifier(target) {
        return false;
    }
    let file = format!("faber-device-{target}");
    let dev_links_dir = home.join("development-links");
    if fs::symlink_metadata(dev_links_dir.join(&file)).is_ok() {
        return true;
    }
    let active = home.join("devices").join(&file);
    fs::read_link(&active).is_ok_and(|link_target| link_target.starts_with(&dev_links_dir))
}

/// Check whether one release entry is compatible with `compat`.
///
/// Enforces:
/// - Major-version alignment (`version.major == compat.version.major`)
/// - Semver range match (`semver::VersionReq::parse(faber_req).matches(&compat.version)`)
/// - For emitters: `protocol_version == Some(compat.protocol_version)` and non-empty `schema_versions`
/// - Every declared tier in `schema_versions` matches `compat`
///
/// # Errors
/// Returns a non-empty list of human-readable incompatibility reasons when the entry does not match.
pub fn check_release_compatibility(
    role: PackageRole,
    version: &Version,
    faber_req: &str,
    protocol_version: Option<u32>,
    schema_versions: &BTreeMap<String, u32>,
    compat: &FaberCompatibility,
) -> Result<(), Vec<String>> {
    let mut reasons = Vec::new();
    if version.major != compat.version.major {
        reasons.push(format!(
            "major version mismatch (package {version} vs faber {})",
            compat.version
        ));
    }
    match VersionReq::parse(faber_req) {
        Ok(req) => {
            if !req.matches(&compat.version) {
                reasons.push(format!(
                    "requires faber `{faber_req}` (active is {})",
                    compat.version
                ));
            }
        }
        Err(err) => {
            reasons.push(format!("invalid faber version range `{faber_req}`: {err}"));
        }
    }
    if role == PackageRole::Emitter {
        match protocol_version {
            Some(pv) if pv == compat.protocol_version => {}
            Some(pv) => reasons.push(format!(
                "protocol_version {pv} != active {}",
                compat.protocol_version
            )),
            None => reasons.push("missing protocol_version".to_owned()),
        }
        if schema_versions.is_empty() {
            reasons.push("emitter declares no schema_versions".to_owned());
        }
    }
    for (tier, &schema) in schema_versions {
        if let Err(reason) = compat.check_schema(tier, schema) {
            reasons.push(reason);
        }
    }
    if reasons.is_empty() {
        Ok(())
    } else {
        Err(reasons)
    }
}

/// Select the platform asset from a release entry according to `role` and `host_triple`.
fn select_asset_for_platform(
    role: PackageRole,
    assets: &BTreeMap<String, CatalogAsset>,
    host_triple: Option<&str>,
) -> Result<(String, CatalogAsset), String> {
    match role {
        PackageRole::Emitter | PackageRole::Device => {
            let kind = role.as_str();
            let triple = host_triple.ok_or_else(|| {
                format!(
                    "no published {kind} triple for host {}-{}",
                    std::env::consts::ARCH,
                    std::env::consts::OS
                )
            })?;
            assets
                .get(triple)
                .cloned()
                .map(|asset| (triple.to_owned(), asset))
                .ok_or_else(|| format!("no asset for host target `{triple}`"))
        }
        PackageRole::Library => {
            if let Some(triple) = host_triple
                && let Some(asset) = assets.get(triple)
            {
                return Ok((triple.to_owned(), asset.clone()));
            }
            if let Some(asset) = assets.get("any") {
                return Ok(("any".to_owned(), asset.clone()));
            }
            let target = host_triple.unwrap_or("unknown");
            Err(format!("no asset for `{target}` or `any`"))
        }
    }
}

/// Validate catalog-level structural invariants before release selection.
fn validate_catalog(catalog: &Catalog, spec: &ScopedSpec) -> Result<(), String> {
    if catalog.schema_version != SCHEMA_VERSION {
        return Err(format!(
            "unsupported catalog schemaVersion {} for {} (expected {SCHEMA_VERSION})",
            catalog.schema_version,
            spec.canonical_name()
        ));
    }
    if catalog.package != spec.canonical_name() {
        return Err(format!(
            "catalog package `{}` does not match requested `{}`",
            catalog.package,
            spec.canonical_name()
        ));
    }
    if !valid_identifier(&catalog.component) {
        return Err(format!("invalid catalog component `{}`", catalog.component));
    }
    if catalog.role == PackageRole::Emitter {
        let target = catalog
            .target
            .as_deref()
            .ok_or_else(|| format!("emitter catalog `{}` is missing `target`", catalog.package))?;
        validate_emitter_target(target)?;
    } else if catalog.role == PackageRole::Device {
        let target = catalog
            .target
            .as_deref()
            .ok_or_else(|| format!("device catalog `{}` is missing `target`", catalog.package))?;
        validate_device_target(target)?;
    }
    if let Some(provider) = catalog.provider.as_deref() {
        validate_library_provider(provider)?;
    }
    Ok(())
}

/// Validate a device plugin target name (e.g. `runtime`, `metal`, `cuda`, `amd`, `cpu`).
fn validate_device_target(target: &str) -> Result<(), String> {
    if !valid_identifier(target) {
        return Err(format!("invalid device target `{target}`"));
    }
    Ok(())
}

/// Validate an emitter target name against reserved built-ins and syntax rules.
fn validate_emitter_target(target: &str) -> Result<(), String> {
    if !valid_identifier(target) || target == "norma" {
        return Err(format!("invalid emitter target `{target}`"));
    }
    if BUILTIN_TARGETS.contains(&target) {
        return Err(format!("cannot shadow built-in target `{target}`"));
    }
    Ok(())
}

/// Validate a library provider name against embedded `norma` and syntax rules.
fn validate_library_provider(provider: &str) -> Result<(), String> {
    if provider == "norma" {
        return Err("cannot shadow embedded norma".to_owned());
    }
    if !valid_identifier(provider) {
        return Err(format!("invalid library provider `{provider}`"));
    }
    Ok(())
}

/// Validate asset filenames and release tag inside a [`CatalogRelease`].
fn validate_release_asset_names(tag: &str, asset: &CatalogAsset) -> Result<(), String> {
    if !valid_asset_segment(tag) {
        return Err(format!("invalid release tag `{tag}`"));
    }
    if !valid_asset_segment(&asset.archive) {
        return Err(format!("invalid archive filename `{}`", asset.archive));
    }
    if !valid_asset_segment(&asset.sha256) {
        return Err(format!("invalid checksum filename `{}`", asset.sha256));
    }
    if !valid_asset_segment(&asset.identity) {
        return Err(format!("invalid identity filename `{}`", asset.identity));
    }
    Ok(())
}

/// Select the highest compatible release (or validate an explicit `@version`) from a [`Catalog`].
///
/// # Errors
/// Returns a clear diagnostic naming the active `faber` version/schemas and why candidate releases
/// were rejected when no compatible release matches.
pub fn select_compatible_release(
    catalog: &Catalog,
    requested_version: Option<&Version>,
    compat: &FaberCompatibility,
    host_triple: Option<&str>,
) -> Result<(CatalogRelease, String, CatalogAsset), String> {
    if catalog.releases.is_empty() {
        return Err(format!(
            "package `{}` declares no releases in its catalog",
            catalog.package
        ));
    }
    match requested_version {
        Some(requested) => select_explicit_release(catalog, requested, compat, host_triple),
        None => select_latest_release(catalog, compat, host_triple),
    }
}

/// Validate and select one explicitly requested `@version` from `catalog`.
fn select_explicit_release(
    catalog: &Catalog,
    requested: &Version,
    compat: &FaberCompatibility,
    host_triple: Option<&str>,
) -> Result<(CatalogRelease, String, CatalogAsset), String> {
    let mut available = Vec::new();
    for entry in &catalog.releases {
        let Ok(ver) = Version::parse(&entry.version) else {
            continue;
        };
        available.push(ver.to_string());
        if &ver != requested {
            continue;
        }
        let mut reasons = check_release_compatibility(
            catalog.role,
            &ver,
            &entry.faber,
            entry.protocol_version,
            &entry.schema_versions,
            compat,
        )
        .err()
        .unwrap_or_default();
        let platform = select_asset_for_platform(catalog.role, &entry.assets, host_triple);
        if let Err(platform_reason) = &platform {
            reasons.push(platform_reason.clone());
        }
        if !reasons.is_empty() {
            return Err(format!(
                "{}@{requested} is incompatible with {}: {}",
                catalog.package,
                compat.summary(),
                reasons.join("; ")
            ));
        }
        let (triple, asset) = platform?;
        validate_release_asset_names(&entry.tag, &asset)?;
        return Ok((entry.clone(), triple, asset));
    }
    Err(format!(
        "version {requested} of `{}` not found (available: {})",
        catalog.package,
        if available.is_empty() {
            "none".to_owned()
        } else {
            available.join(", ")
        }
    ))
}

/// Select the highest compatible non-prerelease entry from `catalog`.
fn select_latest_release(
    catalog: &Catalog,
    compat: &FaberCompatibility,
    host_triple: Option<&str>,
) -> Result<(CatalogRelease, String, CatalogAsset), String> {
    let mut best: Option<(Version, CatalogRelease, String, CatalogAsset)> = None;
    let mut rejections = Vec::new();
    for entry in &catalog.releases {
        let Ok(ver) = Version::parse(&entry.version) else {
            rejections.push(format!("{}: invalid semver", entry.version));
            continue;
        };
        if !ver.pre.is_empty() {
            rejections.push(format!("{ver}: prerelease"));
            continue;
        }
        let mut reasons = check_release_compatibility(
            catalog.role,
            &ver,
            &entry.faber,
            entry.protocol_version,
            &entry.schema_versions,
            compat,
        )
        .err()
        .unwrap_or_default();
        let platform = select_asset_for_platform(catalog.role, &entry.assets, host_triple);
        if let Err(platform_reason) = &platform {
            reasons.push(platform_reason.clone());
        }
        if !reasons.is_empty() {
            rejections.push(format!("{ver}: {}", reasons.join(", ")));
            continue;
        }
        let (triple, asset) = platform?;
        if let Err(err) = validate_release_asset_names(&entry.tag, &asset) {
            rejections.push(format!("{ver}: {err}"));
            continue;
        }
        if best
            .as_ref()
            .is_none_or(|(current, _, _, _)| ver > *current)
        {
            best = Some((ver, entry.clone(), triple, asset));
        }
    }
    match best {
        Some((_, release, triple, asset)) => Ok((release, triple, asset)),
        None => Err(format!(
            "no compatible release of `{}` found for {} (checked: {})",
            catalog.package,
            compat.summary(),
            rejections.join("; ")
        )),
    }
}

/// Minimal GitHub release row used for `<owner>/<package>` Releases API fallback.
#[derive(Debug, Deserialize)]
struct GithubReleaseRow {
    tag_name: String,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    prerelease: bool,
    #[serde(default)]
    assets: Vec<GithubReleaseAssetRow>,
}

/// Minimal GitHub release asset row.
#[derive(Debug, Deserialize)]
struct GithubReleaseAssetRow {
    name: String,
}

/// Parse a release tag (`v<semver>` or `<package>-v<semver>`) into a semver version.
fn parse_repo_release_tag(tag: &str, package: &str) -> Option<Version> {
    let prefix = format!("{package}-v");
    let raw = tag
        .strip_prefix(&prefix)
        .or_else(|| tag.strip_prefix('v'))?;
    Version::parse(raw).ok()
}

/// Pick the best matching `*.identity.json` asset name on a GitHub release for `host_triple`.
fn pick_identity_asset_name(
    assets: &[GithubReleaseAssetRow],
    host_triple: Option<&str>,
) -> Option<(String, String)> {
    if let Some(triple) = host_triple {
        let suffix = format!("-{triple}.identity.json");
        if let Some(row) = assets
            .iter()
            .find(|asset| asset.name.ends_with(&suffix) && valid_asset_segment(&asset.name))
        {
            return Some((triple.to_owned(), row.name.clone()));
        }
    }
    if let Some(row) = assets.iter().find(|asset| {
        asset.name.ends_with("-any.identity.json") && valid_asset_segment(&asset.name)
    }) {
        return Some(("any".to_owned(), row.name.clone()));
    }
    None
}

/// Fetch candidate non-draft, non-prerelease GitHub release rows sorted newest-first.
fn fetch_repo_release_rows(
    spec: &ScopedSpec,
    transport: &mut dyn RegistryTransport,
) -> Result<Vec<(Version, GithubReleaseRow)>, String> {
    let mut candidates = Vec::new();
    for page in 1..=MAX_RELEASE_PAGES {
        let url = spec.repo_releases_api(page);
        let body = match transport.fetch_bytes(&url) {
            Ok(bytes) => bytes,
            Err(FetchError::NotFound(_)) if page == 1 => {
                return Err(format!(
                    "package `{}` not found: static catalog `{}` returned 404 and GitHub Releases `{}` returned 404",
                    spec.canonical_name(),
                    spec.catalog_url(None),
                    url
                ));
            }
            Err(FetchError::NotFound(_)) => break,
            Err(FetchError::Failed(err)) => return Err(err),
        };
        let rows: Vec<GithubReleaseRow> = serde_json::from_slice(&body)
            .map_err(|err| format!("cannot parse GitHub releases from {url}: {err}"))?;
        let count = rows.len();
        for row in rows {
            if row.draft || row.prerelease {
                continue;
            }
            let Some(version) = parse_repo_release_tag(&row.tag_name, &spec.package) else {
                continue;
            };
            if spec.version.is_none() && !version.pre.is_empty() {
                continue;
            }
            candidates.push((version, row));
        }
        if count < 100 {
            break;
        }
    }
    candidates.sort_by(|(a, _), (b, _)| b.cmp(a));
    Ok(candidates)
}

/// Evaluate one `<owner>/<package>` GitHub release row carrying a matching `.identity.json` asset.
enum CandidateVerdict {
    Compatible(Box<ResolvedRelease>),
    Rejected(String),
}

/// Context shared while evaluating candidate releases from `<owner>/<package>` GitHub Releases.
struct RepoReleaseContext<'a> {
    spec: &'a ScopedSpec,
    download_base: &'a str,
    compat: &'a FaberCompatibility,
}

fn evaluate_repo_release_candidate(
    ctx: &RepoReleaseContext<'_>,
    version: &Version,
    row: &GithubReleaseRow,
    selected_triple: &str,
    identity_name: &str,
    transport: &mut dyn RegistryTransport,
) -> Result<CandidateVerdict, String> {
    let spec = ctx.spec;
    let download_base = ctx.download_base;
    let compat = ctx.compat;
    let identity_url = format!("{download_base}/{}/{identity_name}", row.tag_name);
    let raw_identity = transport
        .fetch_bytes(&identity_url)
        .map_err(|err| format!("cannot fetch identity receipt {identity_url}: {err}"))?;
    let identity: ReleaseIdentity = serde_json::from_slice(&raw_identity)
        .map_err(|err| format!("cannot parse identity receipt {identity_url}: {err}"))?;
    if identity.schema_version != SCHEMA_VERSION {
        return Ok(CandidateVerdict::Rejected(format!(
            "{version}: unsupported identity schemaVersion {}",
            identity.schema_version
        )));
    }
    if identity.package != spec.canonical_name() {
        return Ok(CandidateVerdict::Rejected(format!(
            "{version}: identity package `{}` != `{}`",
            identity.package,
            spec.canonical_name()
        )));
    }
    if identity.version != version.to_string() {
        return Ok(CandidateVerdict::Rejected(format!(
            "{version}: identity version `{}` != tag `{version}`",
            identity.version
        )));
    }
    let sha256_name = format!("{}.sha256", identity.archive);
    let has_archive = row.assets.iter().any(|a| a.name == identity.archive);
    let has_sha256 = row.assets.iter().any(|a| a.name == sha256_name);
    if !has_archive || !has_sha256 {
        return Ok(CandidateVerdict::Rejected(format!(
            "{version}: release `{}` is missing archive or .sha256 companion",
            row.tag_name
        )));
    }
    if let Err(reasons) = check_release_compatibility(
        identity.role,
        version,
        &identity.faber,
        identity.protocol_version,
        &identity.schema_versions,
        compat,
    ) {
        return Ok(CandidateVerdict::Rejected(format!(
            "{version}: {}",
            reasons.join(", ")
        )));
    }
    if identity.role == PackageRole::Emitter {
        let Some(target) = identity.target.as_deref() else {
            return Ok(CandidateVerdict::Rejected(format!(
                "{version}: emitter identity missing `target`"
            )));
        };
        validate_emitter_target(target)?;
        if selected_triple == "any" {
            return Ok(CandidateVerdict::Rejected(format!(
                "{version}: emitter cannot use `any` triple"
            )));
        }
    } else if identity.role == PackageRole::Device {
        let Some(target) = identity.target.as_deref() else {
            return Ok(CandidateVerdict::Rejected(format!(
                "{version}: device identity missing `target`"
            )));
        };
        validate_device_target(target)?;
        if selected_triple == "any" {
            return Ok(CandidateVerdict::Rejected(format!(
                "{version}: device cannot use `any` triple"
            )));
        }
    }
    let asset = CatalogAsset {
        archive: identity.archive.clone(),
        sha256: sha256_name,
        identity: identity_name.to_owned(),
    };
    validate_release_asset_names(&row.tag_name, &asset)?;
    let mut assets_map = BTreeMap::new();
    assets_map.insert(selected_triple.to_owned(), asset.clone());
    let release = CatalogRelease {
        version: identity.version.clone(),
        tag: row.tag_name.clone(),
        faber: identity.faber.clone(),
        protocol_version: identity.protocol_version,
        schema_versions: identity.schema_versions.clone(),
        assets: assets_map,
    };
    Ok(CandidateVerdict::Compatible(Box::new(ResolvedRelease {
        spec: spec.clone(),
        role: identity.role,
        component: identity.component.clone(),
        target: identity.target.clone(),
        provider: identity.provider.clone(),
        origin: ReleaseOrigin::GithubReleases,
        release_repo: format!("{}/{}", spec.owner, spec.package),
        download_base: download_base.to_owned(),
        release,
        selected_triple: selected_triple.to_owned(),
        asset,
        prefetched_identity: Some(identity),
    })))
}

/// Resolve a scoped package from `<owner>/<package>` GitHub Releases carrying `.identity.json`.
fn resolve_from_repo_releases(
    spec: &ScopedSpec,
    compat: &FaberCompatibility,
    host_triple: Option<&str>,
    transport: &mut dyn RegistryTransport,
) -> Result<ResolveOutcome, String> {
    let candidates = fetch_repo_release_rows(spec, transport)?;
    let download_base = spec.repo_download_base();
    let mut saw_any_identity_asset = false;
    let mut rejections = Vec::new();
    let mut fetched = 0_usize;

    for (version, row) in &candidates {
        let has_any_identity = row
            .assets
            .iter()
            .any(|asset| asset.name.ends_with(".identity.json"));
        if has_any_identity {
            saw_any_identity_asset = true;
        }
        if let Some(requested) = spec.version.as_ref()
            && version != requested
        {
            continue;
        }
        let Some((selected_triple, identity_name)) =
            pick_identity_asset_name(&row.assets, host_triple)
        else {
            if has_any_identity {
                rejections.push(format!(
                    "{version}: no identity asset for host `{}` or `any`",
                    host_triple.unwrap_or("unknown")
                ));
            }
            continue;
        };
        if fetched >= MAX_FALLBACK_IDENTITIES {
            break;
        }
        fetched += 1;
        let ctx = RepoReleaseContext {
            spec,
            download_base: &download_base,
            compat,
        };
        match evaluate_repo_release_candidate(
            &ctx,
            version,
            row,
            &selected_triple,
            &identity_name,
            transport,
        )? {
            CandidateVerdict::Compatible(resolved) => return Ok(ResolveOutcome::Release(resolved)),
            CandidateVerdict::Rejected(reason) => rejections.push(reason),
        }
    }

    if !saw_any_identity_asset {
        return Ok(ResolveOutcome::FallbackToSource(spec.as_github_spec()));
    }
    if let Some(requested) = spec.version.as_ref() {
        let detail = if rejections.is_empty() {
            format!(
                "version {requested} not found in {}/{} releases",
                spec.owner, spec.package
            )
        } else {
            rejections.join("; ")
        };
        return Err(format!(
            "{}@{requested} is incompatible with {}: {detail}",
            spec.canonical_name(),
            compat.summary()
        ));
    }
    Err(format!(
        "no compatible release of `{}` found in {}/{} for {} (checked: {})",
        spec.canonical_name(),
        spec.owner,
        spec.package,
        compat.summary(),
        rejections.join("; ")
    ))
}

/// Resolve `@<owner>/<package>[@<ver>]` against `<owner>/releases` catalog, falling back to
/// `<owner>/<package>` GitHub Releases and finally pure source.
///
/// # Errors
/// Returns an error on network/JSON failure, incompatible versions, or missing package.
pub fn resolve_scoped(
    spec: &ScopedSpec,
    compat: &FaberCompatibility,
    host_triple: Option<&str>,
    base_url: Option<&str>,
    transport: &mut dyn RegistryTransport,
) -> Result<ResolveOutcome, String> {
    let catalog_url = spec.catalog_url(base_url);
    match transport.fetch_bytes(&catalog_url) {
        Ok(bytes) => {
            let catalog: Catalog = serde_json::from_slice(&bytes)
                .map_err(|err| format!("cannot parse catalog `{catalog_url}`: {err}"))?;
            validate_catalog(&catalog, spec)?;
            let (release, selected_triple, asset) =
                select_compatible_release(&catalog, spec.version.as_ref(), compat, host_triple)?;
            Ok(ResolveOutcome::Release(Box::new(ResolvedRelease {
                spec: spec.clone(),
                role: catalog.role,
                component: catalog.component,
                target: catalog.target,
                provider: catalog.provider,
                origin: ReleaseOrigin::Catalog,
                release_repo: format!("{}/releases", spec.owner),
                download_base: spec.catalog_download_base(base_url),
                release,
                selected_triple,
                asset,
                prefetched_identity: None,
            })))
        }
        Err(FetchError::NotFound(_)) => {
            if base_url.is_some() {
                return Err(format!(
                    "catalog not found at `{catalog_url}` for `{}`",
                    spec.canonical_name()
                ));
            }
            resolve_from_repo_releases(spec, compat, host_triple, transport)
        }
        Err(FetchError::Failed(err)) => Err(err),
    }
}

/// Validate a downloaded `.identity.json` against the resolved release and active `faber`.
fn verify_identity(
    identity: &ReleaseIdentity,
    resolved: &ResolvedRelease,
    compat: &FaberCompatibility,
) -> Result<(String, Option<String>), String> {
    if identity.schema_version != SCHEMA_VERSION {
        return Err(format!(
            "unsupported identity schemaVersion {} (expected {SCHEMA_VERSION})",
            identity.schema_version
        ));
    }
    if identity.package != resolved.spec.canonical_name() {
        return Err(format!(
            "identity package `{}` does not match `{}`",
            identity.package,
            resolved.spec.canonical_name()
        ));
    }
    if identity.component != resolved.component || !valid_identifier(&identity.component) {
        return Err(format!(
            "identity component `{}` does not match `{}`",
            identity.component, resolved.component
        ));
    }
    if identity.version != resolved.release.version {
        return Err(format!(
            "identity version `{}` does not match release `{}`",
            identity.version, resolved.release.version
        ));
    }
    if identity.role != resolved.role {
        return Err(format!(
            "identity role `{}` does not match expected `{}`",
            identity.role.as_str(),
            resolved.role.as_str()
        ));
    }
    if identity.target != resolved.target {
        return Err(format!(
            "identity target `{:?}` does not match expected `{:?}`",
            identity.target, resolved.target
        ));
    }
    if identity.archive != resolved.asset.archive {
        return Err(format!(
            "identity archive `{}` does not match expected `{}`",
            identity.archive, resolved.asset.archive
        ));
    }
    if identity.target_triple != resolved.selected_triple {
        return Err(format!(
            "identity target_triple `{}` does not match expected `{}`",
            identity.target_triple, resolved.selected_triple
        ));
    }
    let version = Version::parse(&identity.version)
        .map_err(|err| format!("invalid identity version `{}`: {err}", identity.version))?;
    if let Err(reasons) = check_release_compatibility(
        identity.role,
        &version,
        &identity.faber,
        identity.protocol_version,
        &identity.schema_versions,
        compat,
    ) {
        return Err(format!(
            "identity receipt for {}@{} is incompatible with {}: {}",
            identity.package,
            identity.version,
            compat.summary(),
            reasons.join("; ")
        ));
    }
    let archive_sha256 = parse_hex_digest(&identity.archive_sha256, "identity archiveSha256")?;
    let binary_sha256 = match identity.role {
        PackageRole::Emitter | PackageRole::Device => {
            let kind = identity.role.as_str();
            let raw = identity
                .binary_sha256
                .as_deref()
                .ok_or_else(|| format!("{kind} identity receipt is missing `binarySha256`"))?;
            Some(parse_hex_digest(raw, "identity binarySha256")?)
        }
        PackageRole::Library => match identity.binary_sha256.as_deref() {
            Some(raw) if !raw.trim().is_empty() => {
                Some(parse_hex_digest(raw, "identity binarySha256")?)
            }
            _ => None,
        },
    };
    Ok((archive_sha256, binary_sha256))
}

/// Extract `bin/<component>` (regular file only) from a verified gzip tar archive into `dest`,
/// returning the extracted file's lowercase SHA-256 hex digest.
///
/// Rejects non-regular entries (symlinks, hardlinks, directories) at `bin/<component>`, duplicate
/// matching entries, and oversized extractions.
///
/// # Errors
/// Returns an error if the archive is malformed, missing `bin/<component>`, or cannot be written.
pub fn extract_archive_binary(
    archive: &[u8],
    component: &str,
    dest: &Path,
) -> Result<String, String> {
    if !valid_identifier(component) {
        return Err(format!("invalid component name `{component}`"));
    }
    let expected =
        PathBuf::from("bin").join(format!("{component}{}", std::env::consts::EXE_SUFFIX));
    let expected_unsuffixed = PathBuf::from("bin").join(component);

    if archive.starts_with(b"PK\x03\x04") {
        return extract_zip_binary(archive, component, &expected, &expected_unsuffixed, dest);
    }

    let decoder = flate2::read::GzDecoder::new(std::io::Cursor::new(archive));
    let mut tar = tar::Archive::new(decoder);
    let entries = tar
        .entries()
        .map_err(|err| format!("cannot read release archive: {err}"))?;
    let mut found_digest: Option<String> = None;

    for entry in entries {
        let mut entry = entry.map_err(|err| format!("cannot read release archive: {err}"))?;
        let raw_path = entry
            .path()
            .map_err(|err| format!("invalid path in release archive: {err}"))?
            .into_owned();
        let path = raw_path.strip_prefix("./").unwrap_or(&raw_path);
        if path != expected && path != expected_unsuffixed {
            continue;
        }
        if found_digest.is_some() {
            return Err(format!(
                "release archive contains duplicate `bin/{component}` entries"
            ));
        }
        if !entry.header().entry_type().is_file() {
            return Err(format!(
                "release archive `bin/{component}` is not a regular file"
            ));
        }
        let mut file = fs::File::create(dest)
            .map_err(|err| format!("cannot create {}: {err}", dest.display()))?;
        let mut hasher = Sha256::new();
        let mut buf = [0_u8; 64 * 1024];
        let mut written = 0_u64;
        loop {
            let count = entry
                .read(&mut buf)
                .map_err(|err| format!("cannot extract bin/{component}: {err}"))?;
            if count == 0 {
                break;
            }
            written = written
                .checked_add(u64::try_from(count).unwrap_or(u64::MAX))
                .ok_or("extracted binary size overflow")?;
            if written > MAX_EXTRACTED_BYTES {
                return Err("extracted binary exceeds size limit".to_owned());
            }
            hasher.update(&buf[..count]);
            file.write_all(&buf[..count])
                .map_err(|err| format!("cannot write {}: {err}", dest.display()))?;
        }
        file.flush()
            .map_err(|err| format!("cannot flush {}: {err}", dest.display()))?;
        drop(file);
        set_executable(dest)?;
        found_digest = Some(hasher.finalize_hex());
    }

    found_digest.ok_or_else(|| format!("release archive does not contain `bin/{component}`"))
}

/// Extract `bin/<component>` (or `bin/<component>.exe`) from a ZIP release archive,
/// streaming bytes into `dest` and returning the lowercase SHA-256 hex digest.
fn extract_zip_binary(
    archive: &[u8],
    component: &str,
    expected: &Path,
    expected_unsuffixed: &Path,
    dest: &Path,
) -> Result<String, String> {
    let mut zip = zip::ZipArchive::new(std::io::Cursor::new(archive))
        .map_err(|err| format!("cannot read zip release archive: {err}"))?;
    let mut found_digest: Option<String> = None;

    for idx in 0..zip.len() {
        let mut entry = zip
            .by_index(idx)
            .map_err(|err| format!("cannot read zip release archive: {err}"))?;
        let normalized = entry.name().replace('\\', "/");
        let trimmed = normalized.strip_prefix("./").unwrap_or(&normalized);
        let path = Path::new(trimmed);
        if path != expected && path != expected_unsuffixed {
            continue;
        }
        if found_digest.is_some() {
            return Err(format!(
                "release archive contains duplicate `bin/{component}` entries"
            ));
        }
        if !entry.is_file() {
            return Err(format!(
                "release archive `bin/{component}` is not a regular file"
            ));
        }
        let mut file = fs::File::create(dest)
            .map_err(|err| format!("cannot create {}: {err}", dest.display()))?;
        let mut hasher = Sha256::new();
        let mut buf = [0_u8; 64 * 1024];
        let mut written = 0_u64;
        loop {
            let count = entry
                .read(&mut buf)
                .map_err(|err| format!("cannot extract bin/{component}: {err}"))?;
            if count == 0 {
                break;
            }
            written = written
                .checked_add(u64::try_from(count).unwrap_or(u64::MAX))
                .ok_or("extracted binary size overflow")?;
            if written > MAX_EXTRACTED_BYTES {
                return Err("extracted binary exceeds size limit".to_owned());
            }
            hasher.update(&buf[..count]);
            file.write_all(&buf[..count])
                .map_err(|err| format!("cannot write {}: {err}", dest.display()))?;
        }
        file.flush()
            .map_err(|err| format!("cannot flush {}: {err}", dest.display()))?;
        drop(file);
        set_executable(dest)?;
        found_digest = Some(hasher.finalize_hex());
    }

    found_digest.ok_or_else(|| format!("release archive does not contain `bin/{component}`"))
}

/// Safely unpack a verified library `.tar.gz` or `.zip` archive into `dest`, rejecting path traversal,
/// symlinks, hardlinks, special files, and excessive entry counts or sizes.
fn extract_library_archive(archive: &[u8], dest: &Path) -> Result<PathBuf, String> {
    if archive.starts_with(b"PK\x03\x04") {
        extract_library_zip(archive, dest)?;
        return locate_library_root(dest);
    }
    let decoder = flate2::read::GzDecoder::new(std::io::Cursor::new(archive));
    let mut decoded = Vec::new();
    decoder
        .take(MAX_EXTRACTED_BYTES + 1)
        .read_to_end(&mut decoded)
        .map_err(|err| format!("invalid gzip archive: {err}"))?;
    if u64::try_from(decoded.len()).unwrap_or(u64::MAX) > MAX_EXTRACTED_BYTES {
        return Err("library archive expands beyond size limit".to_owned());
    }

    let mut tar = tar::Archive::new(std::io::Cursor::new(decoded));
    let mut entries_count = 0_usize;
    let mut total_bytes = 0_u64;

    for entry in tar
        .entries()
        .map_err(|err| format!("invalid tar archive: {err}"))?
    {
        let mut entry = entry.map_err(|err| format!("invalid tar archive: {err}"))?;
        entries_count += 1;
        if entries_count > MAX_ARCHIVE_ENTRIES {
            return Err("library archive has too many entries".to_owned());
        }
        let raw_path = entry
            .path()
            .map_err(|err| format!("invalid archive path: {err}"))?
            .into_owned();
        let mut relative = PathBuf::new();
        for component in raw_path.components() {
            match component {
                Component::CurDir => {}
                Component::Normal(name) => relative.push(name),
                _ => return Err("unsafe path in library archive".to_owned()),
            }
        }
        if relative.components().count() > MAX_ARCHIVE_DEPTH {
            return Err("library archive nesting exceeds limit".to_owned());
        }
        let kind = entry.header().entry_type();
        if relative.as_os_str().is_empty() {
            if !kind.is_dir() {
                return Err("invalid archive root entry".to_owned());
            }
            continue;
        }
        let target = dest.join(&relative);
        if kind.is_dir() {
            fs::create_dir_all(&target).map_err(|err| err.to_string())?;
        } else if kind.is_file() {
            let size = entry.size();
            total_bytes = total_bytes
                .checked_add(size)
                .ok_or("library archive size overflow")?;
            if total_bytes > MAX_EXTRACTED_BYTES {
                return Err("library archive exceeds size limit".to_owned());
            }
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent).map_err(|err| err.to_string())?;
            }
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&target)
                .map_err(|err| err.to_string())?;
            let written = std::io::copy(&mut entry.by_ref().take(size + 1), &mut file)
                .map_err(|err| format!("cannot extract archive file: {err}"))?;
            if written != size {
                return Err("truncated file in library archive".to_owned());
            }
        } else {
            return Err("library archive contains a link or special file".to_owned());
        }
    }

    locate_library_root(dest)
}

/// Unpack a `.zip` library archive into `dest` with the same confinement and budget checks as tar.
fn extract_library_zip(archive: &[u8], dest: &Path) -> Result<(), String> {
    let mut zip = zip::ZipArchive::new(std::io::Cursor::new(archive))
        .map_err(|err| format!("invalid zip archive: {err}"))?;
    if zip.len() > MAX_ARCHIVE_ENTRIES {
        return Err("library archive has too many entries".to_owned());
    }
    let mut total_bytes = 0_u64;
    for idx in 0..zip.len() {
        let mut entry = zip
            .by_index(idx)
            .map_err(|err| format!("invalid zip archive: {err}"))?;
        let normalized = entry.name().replace('\\', "/");
        let raw_path = Path::new(&normalized);
        let mut relative = PathBuf::new();
        for component in raw_path.components() {
            match component {
                Component::CurDir => {}
                Component::Normal(name) => relative.push(name),
                _ => return Err("unsafe path in library archive".to_owned()),
            }
        }
        if relative.components().count() > MAX_ARCHIVE_DEPTH {
            return Err("library archive nesting exceeds limit".to_owned());
        }
        if relative.as_os_str().is_empty() {
            continue;
        }
        let target = dest.join(&relative);
        if entry.is_dir() {
            fs::create_dir_all(&target).map_err(|err| err.to_string())?;
        } else if entry.is_file() {
            let size = entry.size();
            total_bytes = total_bytes
                .checked_add(size)
                .ok_or("library archive size overflow")?;
            if total_bytes > MAX_EXTRACTED_BYTES {
                return Err("library archive exceeds size limit".to_owned());
            }
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent).map_err(|err| err.to_string())?;
            }
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&target)
                .map_err(|err| err.to_string())?;
            let written = std::io::copy(&mut entry.by_ref().take(size + 1), &mut file)
                .map_err(|err| format!("cannot extract archive file: {err}"))?;
            if written != size {
                return Err("truncated file in library archive".to_owned());
            }
        } else {
            return Err("library archive contains a link or special file".to_owned());
        }
    }
    Ok(())
}

/// Locate the extracted library root (`dest` or its single top-level directory containing `faber.toml`).
fn locate_library_root(dest: &Path) -> Result<PathBuf, String> {
    // Accept either a root-level `faber.toml` or a single top-level directory containing `faber.toml`.
    if dest.join("faber.toml").is_file() {
        return Ok(dest.to_path_buf());
    }
    let mut top_dirs = Vec::new();
    for entry in fs::read_dir(dest).map_err(|err| err.to_string())? {
        let entry = entry.map_err(|err| err.to_string())?;
        if entry.file_type().map_err(|err| err.to_string())?.is_dir() {
            top_dirs.push(entry.path());
        } else {
            return Err("library archive is missing root `faber.toml`".to_owned());
        }
    }
    match top_dirs.as_slice() {
        [single] if single.join("faber.toml").is_file() => Ok(single.clone()),
        _ => Err(
            "library archive must contain `faber.toml` at root or inside one top-level directory"
                .to_owned(),
        ),
    }
}

/// Set mode 0755 on an extracted executable file on Unix.
#[cfg(unix)]
fn set_executable(path: &Path) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o755))
        .map_err(|err| format!("cannot make {} executable: {err}", path.display()))
}

#[cfg(not(unix))]
fn set_executable(_path: &Path) -> Result<(), String> {
    Ok(())
}

/// Atomically point `<dir>/<link_name>` at relative target `<target_name>`.
///
/// On Unix this creates and renames a relative symlink. On Windows (where standard accounts
/// cannot create symlinks without Developer Mode) this stages a copy of the versioned artifact
/// into `<dir>/<link_name>` and records `<target_name>` in `<dir>/.<link_name>.active`.
///
/// # Errors
/// Returns an error on symlink, copy, or rename failure.
#[cfg(unix)]
pub fn point_relative_symlink(
    dir: &Path,
    link_name: &str,
    target_name: &str,
) -> Result<(), String> {
    let link = dir.join(link_name);
    let temp_dir = tempfile::Builder::new()
        .prefix(".link-")
        .tempdir_in(dir)
        .map_err(|err| format!("cannot stage symlink in {}: {err}", dir.display()))?;
    let staged = temp_dir.path().join("active");
    std::os::unix::fs::symlink(target_name, &staged)
        .map_err(|err| format!("cannot create symlink for `{link_name}`: {err}"))?;
    fs::rename(&staged, &link)
        .map_err(|err| format!("cannot activate {} -> {target_name}: {err}", link.display()))
}

#[cfg(not(unix))]
fn active_marker_path(dir: &Path, link_name: &str) -> PathBuf {
    dir.join(format!(".{link_name}.active"))
}

#[cfg(not(unix))]
fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst)
        .map_err(|err| format!("cannot create directory {}: {err}", dst.display()))?;
    for entry in fs::read_dir(src).map_err(|err| format!("cannot read {}: {err}", src.display()))? {
        let entry = entry.map_err(|err| format!("cannot read {}: {err}", src.display()))?;
        let file_type = entry
            .file_type()
            .map_err(|err| format!("cannot inspect {}: {err}", entry.path().display()))?;
        let target = dst.join(entry.file_name());
        if file_type.is_dir() {
            copy_dir_recursive(&entry.path(), &target)?;
        } else if file_type.is_file() {
            fs::copy(entry.path(), &target)
                .map_err(|err| format!("cannot copy {}: {err}", target.display()))?;
        }
    }
    Ok(())
}

#[cfg(not(unix))]
pub fn point_relative_symlink(
    dir: &Path,
    link_name: &str,
    target_name: &str,
) -> Result<(), String> {
    let source = dir.join(target_name);
    let active = dir.join(link_name);
    let temp_dir = tempfile::Builder::new()
        .prefix(".link-")
        .tempdir_in(dir)
        .map_err(|err| format!("cannot stage activation in {}: {err}", dir.display()))?;
    let staged = temp_dir.path().join("active");
    let meta = fs::metadata(&source)
        .map_err(|err| format!("cannot inspect {}: {err}", source.display()))?;
    if meta.is_dir() {
        copy_dir_recursive(&source, &staged)?;
        if active.exists() {
            if active.is_dir() {
                fs::remove_dir_all(&active)
                    .map_err(|err| format!("cannot replace {}: {err}", active.display()))?;
            } else {
                fs::remove_file(&active)
                    .map_err(|err| format!("cannot replace {}: {err}", active.display()))?;
            }
        }
        fs::rename(&staged, &active).map_err(|err| {
            format!(
                "cannot activate {} -> {target_name}: {err}",
                active.display()
            )
        })?;
    } else {
        fs::copy(&source, &staged)
            .map_err(|err| format!("cannot stage {}: {err}", source.display()))?;
        if active.exists() {
            fs::remove_file(&active)
                .map_err(|err| format!("cannot replace {}: {err}", active.display()))?;
        }
        fs::rename(&staged, &active).map_err(|err| {
            format!(
                "cannot activate {} -> {target_name}: {err}",
                active.display()
            )
        })?;
    }
    fs::write(
        active_marker_path(dir, link_name),
        format!("{target_name}\n"),
    )
    .map_err(|err| format!("cannot record active marker for `{link_name}`: {err}"))
}

/// Read the active versioned target recorded for `active_path`.
fn read_active_target(active_path: &Path) -> Option<PathBuf> {
    #[cfg(unix)]
    {
        fs::read_link(active_path).ok()
    }
    #[cfg(not(unix))]
    {
        if !active_path.exists() {
            return None;
        }
        let dir = active_path.parent()?;
        let name = active_path.file_name()?.to_str()?;
        let marker = fs::read_to_string(active_marker_path(dir, name)).ok()?;
        let trimmed = marker.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(PathBuf::from(trimmed))
        }
    }
}

/// Remove an active slot (symlink on Unix, or activated copy + marker on Windows).
fn remove_active_slot(active_path: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        fs::remove_file(active_path)
            .map_err(|err| format!("cannot remove {}: {err}", active_path.display()))
    }
    #[cfg(not(unix))]
    {
        match fs::symlink_metadata(active_path) {
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(format!("cannot inspect {}: {err}", active_path.display())),
            Ok(meta) => {
                if meta.file_type().is_dir() {
                    fs::remove_dir_all(active_path)
                        .map_err(|err| format!("cannot remove {}: {err}", active_path.display()))?;
                } else {
                    fs::remove_file(active_path)
                        .map_err(|err| format!("cannot remove {}: {err}", active_path.display()))?;
                }
            }
        }
        if let Some(dir) = active_path.parent()
            && let Some(name) = active_path.file_name().and_then(|s| s.to_str())
        {
            match fs::remove_file(active_marker_path(dir, name)) {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => {
                    return Err(format!("cannot remove active marker for `{name}`: {err}"));
                }
            }
        }
        Ok(())
    }
}

/// Stream a file's bytes into a lowercase SHA-256 hex digest.
fn sha256_file_hex(path: &Path) -> Result<String, String> {
    let mut file =
        fs::File::open(path).map_err(|err| format!("cannot read {}: {err}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0_u8; 64 * 1024];
    loop {
        let count = file
            .read(&mut buf)
            .map_err(|err| format!("cannot read {}: {err}", path.display()))?;
        if count == 0 {
            break;
        }
        hasher.update(&buf[..count]);
    }
    Ok(hasher.finalize_hex())
}

/// Run `<binary> capabilities` and validate protocol, target, and schema versions against `compat`.
///
/// Suitable for Phase 3 (`faber update`) syncing against a newly installed `faber` version whose
/// schemas may differ from the running binary, and as a standalone fallback verifier.
///
/// # Errors
/// Returns an error if the executable fails, returns invalid JSON, or mismatches `expected_target`
/// or `compat`.
pub fn verify_emitter_capabilities(
    binary: &Path,
    expected_target: &str,
    compat: &FaberCompatibility,
) -> Result<(), String> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum TierItem {
        Object {
            tier: String,
            schema_version: Option<u32>,
        },
        Word(String),
    }
    #[derive(Deserialize)]
    struct Caps {
        protocol_version: u32,
        target: String,
        input_tiers: Vec<TierItem>,
        #[serde(default)]
        schema_versions: BTreeMap<String, u32>,
    }

    let output = Command::new(binary)
        .arg("capabilities")
        .stdin(Stdio::null())
        .output()
        .map_err(|err| format!("cannot run `{} capabilities`: {err}", binary.display()))?;
    if !output.status.success() {
        return Err(format!(
            "`{} capabilities` failed ({})",
            binary.display(),
            output.status
        ));
    }
    let caps: Caps = serde_json::from_slice(&output.stdout).map_err(|err| {
        format!(
            "invalid capabilities JSON from `{}`: {err}",
            binary.display()
        )
    })?;
    if caps.protocol_version != compat.protocol_version {
        return Err(format!(
            "emitter `{}` declares protocol_version {}, expected {}",
            binary.display(),
            caps.protocol_version,
            compat.protocol_version
        ));
    }
    if caps.target != expected_target {
        return Err(format!(
            "emitter `{}` declares target `{}`, expected `{expected_target}`",
            binary.display(),
            caps.target
        ));
    }
    if caps.input_tiers.is_empty() {
        return Err(format!(
            "emitter `{}` declares no input_tiers",
            binary.display()
        ));
    }
    let mut declared = std::collections::BTreeSet::new();
    for item in caps.input_tiers {
        let (tier, explicit) = match item {
            TierItem::Object {
                tier,
                schema_version,
            } => (tier, schema_version),
            TierItem::Word(tier) => (tier, None),
        };
        if !declared.insert(tier.clone()) {
            return Err(format!(
                "emitter `{}` declares duplicate tier `{tier}`",
                binary.display()
            ));
        }
        let mapped = caps.schema_versions.get(&tier).copied();
        if explicit.is_some() && mapped.is_some() && explicit != mapped {
            return Err(format!(
                "emitter `{}` declares conflicting schema versions for tier `{tier}`",
                binary.display()
            ));
        }
        let schema = explicit.or(mapped).ok_or_else(|| {
            format!(
                "emitter `{}` omits schema_version for tier `{tier}`",
                binary.display()
            )
        })?;
        compat.check_schema(&tier, schema)?;
    }
    for tier in caps.schema_versions.keys() {
        if !declared.contains(tier) {
            return Err(format!(
                "emitter `{}` declares schema for undeclared tier `{tier}`",
                binary.display()
            ));
        }
    }
    Ok(())
}

/// Path to a scoped package receipt file under `<home>/packages/<owner>/<package>.toml`.
fn receipt_path(home: &Path, owner: &str, package: &str) -> PathBuf {
    home.join("packages")
        .join(owner)
        .join(format!("{package}.toml"))
}

/// Write a [`ReleaseReceipt`] atomically under `<home>/packages/<owner>/<package>.toml`.
fn write_receipt(home: &Path, receipt: &ReleaseReceipt) -> Result<(), String> {
    let path = receipt_path(home, &receipt.owner, &receipt.name);
    let dir = path
        .parent()
        .ok_or_else(|| "invalid receipt path".to_owned())?;
    fs::create_dir_all(dir).map_err(|err| format!("cannot create {}: {err}", dir.display()))?;
    let text =
        toml::to_string(receipt).map_err(|err| format!("cannot serialize receipt: {err}"))?;
    let mut temp = tempfile::Builder::new()
        .prefix(".receipt-")
        .tempfile_in(dir)
        .map_err(|err| format!("cannot stage receipt: {err}"))?;
    temp.write_all(text.as_bytes())
        .map_err(|err| format!("cannot write receipt: {err}"))?;
    temp.persist(&path)
        .map_err(|err| format!("cannot persist {}: {}", path.display(), err.error))?;
    Ok(())
}

/// Read an existing [`ReleaseReceipt`] for `@<owner>/<package>` if present.
fn read_receipt(home: &Path, owner: &str, package: &str) -> Result<Option<ReleaseReceipt>, String> {
    let path = receipt_path(home, owner, package);
    match fs::read_to_string(&path) {
        Ok(text) => {
            let parsed: ReleaseReceipt = toml::from_str(&text)
                .map_err(|err| format!("invalid receipt {}: {err}", path.display()))?;
            Ok(Some(parsed))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(format!("cannot read {}: {err}", path.display())),
    }
}

/// List all scoped release packages recorded under `<home>/packages/`.
///
/// # Errors
/// Returns an error if the packages directory exists but cannot be read or contains a corrupt receipt.
pub fn list_installed(home: &Path) -> Result<Vec<ReleaseReceipt>, String> {
    let root = home.join("packages");
    let owners = match fs::read_dir(&root) {
        Ok(entries) => entries,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(format!("cannot read {}: {err}", root.display())),
    };
    let mut receipts = Vec::new();
    for owner_entry in owners {
        let owner_entry = owner_entry.map_err(|err| err.to_string())?;
        if !owner_entry
            .file_type()
            .map_err(|err| err.to_string())?
            .is_dir()
        {
            continue;
        }
        let files = fs::read_dir(owner_entry.path()).map_err(|err| err.to_string())?;
        for file_entry in files {
            let file_entry = file_entry.map_err(|err| err.to_string())?;
            let path = file_entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("toml") {
                continue;
            }
            if !file_entry
                .file_type()
                .map_err(|err| err.to_string())?
                .is_file()
            {
                continue;
            }
            let text = fs::read_to_string(&path)
                .map_err(|err| format!("cannot read {}: {err}", path.display()))?;
            let receipt: ReleaseReceipt = toml::from_str(&text)
                .map_err(|err| format!("invalid receipt {}: {err}", path.display()))?;
            receipts.push(receipt);
        }
    }
    receipts.sort_by(|a, b| a.package.cmp(&b.package));
    Ok(receipts)
}

/// Find installed scoped release receipts matching `selector` (`@owner/pkg`, `pkg`, target, or provider).
///
/// # Errors
/// Returns an error if installed receipts cannot be enumerated.
pub fn find_matching_receipts(home: &Path, selector: &str) -> Result<Vec<ReleaseReceipt>, String> {
    let all = list_installed(home)?;
    Ok(all
        .into_iter()
        .filter(|receipt| receipt.matches_selector(selector))
        .collect())
}

/// Destination slot for an emitter (`emitters/faber-emit-<target>`), device plugin
/// (`devices/faber-device-<target>`), or scoped library (`libraries/@<owner>/<package>`).
#[derive(Clone, Copy)]
enum ActivationSlot<'a> {
    Emitter { target: &'a str },
    Device { target: &'a str },
    Library { owner: &'a str, package: &'a str },
}

/// Check destination collision rules before activating an emitter, device, or library symlink.
fn check_activation_destination(
    home: &Path,
    slot: ActivationSlot<'_>,
    package: &str,
    force: bool,
) -> Result<(), String> {
    let (role, active_dir, link_name, display_slot) = match slot {
        ActivationSlot::Emitter { target } => {
            if has_dev_link(home, target) {
                return Err(format!(
                    "cannot activate emitter `{target}`: a development link is active at {}; remove it first with `faber library remove faber-emit-{target}`",
                    home.join("development-links")
                        .join(format!("faber-emit-{target}"))
                        .display()
                ));
            }
            (
                PackageRole::Emitter,
                home.join("emitters"),
                emitter_active_name(target),
                target.to_owned(),
            )
        }
        ActivationSlot::Device { target } => {
            if has_device_dev_link(home, target) {
                return Err(format!(
                    "cannot activate device `{target}`: a development link is active at {}; remove it first with `faber library remove faber-device-{target}`",
                    home.join("development-links")
                        .join(format!("faber-device-{target}"))
                        .display()
                ));
            }
            (
                PackageRole::Device,
                home.join("devices"),
                device_active_name(target),
                target.to_owned(),
            )
        }
        ActivationSlot::Library {
            owner,
            package: pkg,
        } => (
            PackageRole::Library,
            home.join("libraries").join(format!("@{owner}")),
            pkg.to_owned(),
            format!("@{owner}/{pkg}"),
        ),
    };

    // Check if a different scoped package already owns this target/library slot.
    for existing in list_installed(home)? {
        if existing.package == package {
            continue;
        }
        let same_slot = match (slot, existing.role) {
            (ActivationSlot::Emitter { target }, PackageRole::Emitter)
            | (ActivationSlot::Device { target }, PackageRole::Device) => {
                existing.target.as_deref() == Some(target)
            }
            (
                ActivationSlot::Library {
                    owner,
                    package: pkg,
                },
                PackageRole::Library,
            ) => existing.owner == owner && existing.name == pkg,
            _ => false,
        };
        if same_slot && !force {
            return Err(format!(
                "{} `{display_slot}` is already managed by `{}`; pass `--force` to replace it or remove it first",
                role.as_str(),
                existing.package
            ));
        }
    }

    let active = active_dir.join(&link_name);
    match fs::symlink_metadata(&active) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(format!("cannot inspect {}: {err}", active.display())),
        Ok(meta) => {
            #[cfg(unix)]
            let target = {
                if !meta.file_type().is_symlink() {
                    return Err(format!(
                        "destination already exists and is not a managed symlink: {}",
                        active.display()
                    ));
                }
                fs::read_link(&active)
                    .map_err(|err| format!("cannot read symlink {}: {err}", active.display()))?
            };
            #[cfg(not(unix))]
            let target = {
                let _meta = meta;
                let Some(recorded) = read_active_target(&active) else {
                    return Err(format!(
                        "destination already exists and is not a managed package installation: {}",
                        active.display()
                    ));
                };
                recorded
            };
            let dev_links = home.join("development-links");
            if target.starts_with(&dev_links) {
                return Err(format!(
                    "cannot overwrite active development link at {}",
                    active.display()
                ));
            }
            // Refuse overwriting a `local_install` snapshot unless explicitly removed first.
            let local_packages = home.join("library-packages");
            if target.starts_with(&local_packages) {
                return Err(format!(
                    "destination {} is managed by a local/source package installation; remove it first with `faber library remove {display_slot}`",
                    active.display()
                ));
            }
            // Managed release links are relative `<link_stem>-<semver>[.exe]`.
            let expected_prefix = format!("{}-", strip_exe_suffix(&link_name));
            let is_managed_release_link = target.components().count() == 1
                && target
                    .to_str()
                    .map(strip_exe_suffix)
                    .and_then(|s| s.strip_prefix(&expected_prefix))
                    .is_some_and(|ver| Version::parse(ver).is_ok());
            if !is_managed_release_link {
                return Err(format!(
                    "destination {} points to unmanaged target `{}`",
                    active.display(),
                    target.display()
                ));
            }
            Ok(())
        }
    }
}

/// Validate an unpacked library snapshot's manifest and package layout, returning its provider name.
fn validate_library_snapshot(
    root: &Path,
    expected_provider: Option<&str>,
) -> Result<String, String> {
    let manifest_path = root.join("faber.toml");
    let meta = fs::symlink_metadata(&manifest_path)
        .map_err(|err| format!("cannot inspect library manifest: {err}"))?;
    if !meta.file_type().is_file() || meta.len() > 1024 * 1024 {
        return Err("library manifest must be a regular file of at most 1 MiB".to_owned());
    }
    let manifest = super::read_manifest(&manifest_path)
        .map_err(|err| format!("invalid library manifest: {err:?}"))?;
    super::validate_manifest(&manifest, &manifest_path)
        .map_err(|err| format!("invalid library manifest: {err:?}"))?;
    let library = manifest
        .library
        .as_ref()
        .ok_or("library release manifest declares no `[library]` section")?;
    validate_library_provider(&library.provider)?;
    if let Some(expected) = expected_provider
        && library.provider != expected
    {
        return Err(format!(
            "library manifest provider `{}` does not match catalog provider `{expected}`",
            library.provider
        ));
    }
    radix::program::discovery::discover_package(root)
        .map_err(|err| format!("invalid library package layout: {err:?}"))?;
    if !root.join(&manifest.paths.source).is_dir() {
        return Err("library source directory does not exist".to_owned());
    }
    Ok(library.provider.clone())
}

/// Stage, verify, and atomically activate an emitter binary into `<home>/emitters/`.
fn stage_and_activate_emitter(
    home: &Path,
    resolved: &ResolvedRelease,
    archive_bytes: &[u8],
    expected_binary_sha: &str,
    verify_emitter: &dyn Fn(&Path, &str) -> Result<(), String>,
) -> Result<(Option<String>, Option<String>, PathBuf, PathBuf), String> {
    let target = resolved
        .target
        .as_deref()
        .ok_or("emitter release is missing `target`")?;
    let emitters_dir = home.join("emitters");
    fs::create_dir_all(&emitters_dir)
        .map_err(|err| format!("cannot create {}: {err}", emitters_dir.display()))?;
    let staged_dir = tempfile::Builder::new()
        .prefix(".stage-")
        .tempdir_in(&emitters_dir)
        .map_err(|err| format!("cannot create staging directory: {err}"))?;
    let staged_bin = staged_dir
        .path()
        .join(format!("{}{EXE_SUFFIX}", resolved.component));
    let actual_binary_sha =
        extract_archive_binary(archive_bytes, &resolved.component, &staged_bin)?;
    if actual_binary_sha != expected_binary_sha {
        return Err(format!(
            "extracted binary SHA-256 mismatch for `{}`: identity says {expected_binary_sha}, got {actual_binary_sha}",
            resolved.spec.canonical_name()
        ));
    }
    verify_emitter(&staged_bin, target)
        .map_err(|err| format!("emitter capabilities verification failed: {err}"))?;
    let versioned_name = emitter_versioned_name(target, &resolved.release.version);
    let versioned_path = emitters_dir.join(&versioned_name);
    if versioned_path.exists() {
        fs::remove_file(&versioned_path)
            .map_err(|err| format!("cannot replace {}: {err}", versioned_path.display()))?;
    }
    fs::rename(&staged_bin, &versioned_path)
        .map_err(|err| format!("cannot install {}: {err}", versioned_path.display()))?;
    let link_name = emitter_active_name(target);
    point_relative_symlink(&emitters_dir, &link_name, &versioned_name)?;
    Ok((
        None,
        Some(target.to_owned()),
        emitters_dir.join(&link_name),
        versioned_path,
    ))
}

/// Stage, verify, and atomically activate a device runtime binary into `<home>/devices/`.
fn stage_and_activate_device(
    home: &Path,
    resolved: &ResolvedRelease,
    archive_bytes: &[u8],
    expected_binary_sha: &str,
) -> Result<(Option<String>, Option<String>, PathBuf, PathBuf), String> {
    let target = resolved
        .target
        .as_deref()
        .ok_or("device release is missing `target`")?;
    let devices_dir = home.join("devices");
    fs::create_dir_all(&devices_dir)
        .map_err(|err| format!("cannot create {}: {err}", devices_dir.display()))?;
    let staged_dir = tempfile::Builder::new()
        .prefix(".stage-")
        .tempdir_in(&devices_dir)
        .map_err(|err| format!("cannot create staging directory: {err}"))?;
    let staged_bin = staged_dir
        .path()
        .join(format!("{}{EXE_SUFFIX}", resolved.component));
    let actual_binary_sha =
        extract_archive_binary(archive_bytes, &resolved.component, &staged_bin)?;
    if actual_binary_sha != expected_binary_sha {
        return Err(format!(
            "extracted binary SHA-256 mismatch for `{}`: identity says {expected_binary_sha}, got {actual_binary_sha}",
            resolved.spec.canonical_name()
        ));
    }
    let versioned_name = device_versioned_name(target, &resolved.release.version);
    let versioned_path = devices_dir.join(&versioned_name);
    if versioned_path.exists() {
        fs::remove_file(&versioned_path)
            .map_err(|err| format!("cannot replace {}: {err}", versioned_path.display()))?;
    }
    fs::rename(&staged_bin, &versioned_path)
        .map_err(|err| format!("cannot install {}: {err}", versioned_path.display()))?;
    let link_name = device_active_name(target);
    point_relative_symlink(&devices_dir, &link_name, &versioned_name)?;
    Ok((
        None,
        Some(target.to_owned()),
        devices_dir.join(&link_name),
        versioned_path,
    ))
}

/// Stage, validate, and atomically activate a library archive into
/// `<home>/libraries/@<owner>/<package>-<version>/` with active link
/// `<home>/libraries/@<owner>/<package> -> <package>-<version>`.
fn stage_and_activate_library(
    home: &Path,
    resolved: &ResolvedRelease,
    archive_bytes: &[u8],
    force: bool,
) -> Result<(Option<String>, Option<String>, PathBuf, PathBuf), String> {
    let owner_dir = home
        .join("libraries")
        .join(format!("@{}", resolved.spec.owner));
    fs::create_dir_all(&owner_dir)
        .map_err(|err| format!("cannot create {}: {err}", owner_dir.display()))?;
    let staged_dir = tempfile::Builder::new()
        .prefix(".stage-")
        .tempdir_in(&owner_dir)
        .map_err(|err| format!("cannot create staging directory: {err}"))?;
    let extracted_root = extract_library_archive(archive_bytes, staged_dir.path())?;
    let provider = validate_library_snapshot(&extracted_root, resolved.provider.as_deref())?;
    check_activation_destination(
        home,
        ActivationSlot::Library {
            owner: &resolved.spec.owner,
            package: &resolved.spec.package,
        },
        &resolved.spec.canonical_name(),
        force,
    )?;
    let versioned_name = format!("{}-{}", resolved.spec.package, resolved.release.version);
    let versioned_path = owner_dir.join(&versioned_name);
    if versioned_path.exists() {
        fs::remove_dir_all(&versioned_path)
            .map_err(|err| format!("cannot replace {}: {err}", versioned_path.display()))?;
    }
    fs::rename(&extracted_root, &versioned_path)
        .map_err(|err| format!("cannot install {}: {err}", versioned_path.display()))?;
    point_relative_symlink(&owner_dir, &resolved.spec.package, &versioned_name)?;
    Ok((
        Some(provider),
        None,
        owner_dir.join(&resolved.spec.package),
        versioned_path,
    ))
}

/// Download, verify, stage, and activate a resolved release (emitter or library).
fn install_resolved_locked(
    home: &Path,
    resolved: &ResolvedRelease,
    compat: &FaberCompatibility,
    force: bool,
    transport: &mut dyn RegistryTransport,
    verify_emitter: &dyn Fn(&Path, &str) -> Result<(), String>,
) -> Result<InstallSummary, String> {
    let existing = read_receipt(home, &resolved.spec.owner, &resolved.spec.package)?;
    let previous_version = existing.as_ref().map(|r| r.active_version.clone());

    if resolved.role == PackageRole::Emitter {
        let target = resolved
            .target
            .as_deref()
            .ok_or("emitter release is missing `target`")?;
        validate_emitter_target(target)?;
        check_activation_destination(
            home,
            ActivationSlot::Emitter { target },
            &resolved.spec.canonical_name(),
            force,
        )?;
    } else if resolved.role == PackageRole::Device {
        let target = resolved
            .target
            .as_deref()
            .ok_or("device release is missing `target`")?;
        validate_device_target(target)?;
        check_activation_destination(
            home,
            ActivationSlot::Device { target },
            &resolved.spec.canonical_name(),
            force,
        )?;
    }

    if let Some(summary) =
        try_reuse_local_version(home, existing.as_ref(), resolved, force, verify_emitter)?
    {
        return Ok(summary);
    }

    let identity = match &resolved.prefetched_identity {
        Some(identity) => identity.clone(),
        None => {
            let identity_url = format!(
                "{}/{}/{}",
                resolved.download_base, resolved.release.tag, resolved.asset.identity
            );
            let raw = transport
                .fetch_bytes(&identity_url)
                .map_err(|err| format!("cannot fetch identity receipt `{identity_url}`: {err}"))?;
            serde_json::from_slice(&raw)
                .map_err(|err| format!("cannot parse identity receipt `{identity_url}`: {err}"))?
        }
    };
    let (identity_archive_sha, identity_binary_sha) = verify_identity(&identity, resolved, compat)?;

    let archive_url = format!(
        "{}/{}/{}",
        resolved.download_base, resolved.release.tag, resolved.asset.archive
    );
    let checksum_url = format!(
        "{}/{}/{}",
        resolved.download_base, resolved.release.tag, resolved.asset.sha256
    );
    let archive_bytes = transport
        .fetch_bytes(&archive_url)
        .map_err(|err| format!("cannot download `{archive_url}`: {err}"))?;
    let checksum_bytes = transport
        .fetch_bytes(&checksum_url)
        .map_err(|err| format!("cannot download `{checksum_url}`: {err}"))?;
    let expected_checksum = parse_checksum(&checksum_bytes)?;
    let actual_archive_sha = sha256_hex(&archive_bytes);
    if actual_archive_sha != expected_checksum {
        return Err(format!(
            "checksum mismatch for `{archive_url}`: expected {expected_checksum}, got {actual_archive_sha}"
        ));
    }
    if actual_archive_sha != identity_archive_sha {
        return Err(format!(
            "archive digest mismatch against identity receipt for `{archive_url}`: identity says {identity_archive_sha}, archive is {actual_archive_sha}"
        ));
    }

    let (provider, target, active_path, versioned_path) = match resolved.role {
        PackageRole::Emitter => {
            let expected_binary_sha = identity_binary_sha
                .as_deref()
                .ok_or("emitter identity receipt is missing `binarySha256`")?;
            stage_and_activate_emitter(
                home,
                resolved,
                &archive_bytes,
                expected_binary_sha,
                verify_emitter,
            )?
        }
        PackageRole::Device => {
            let expected_binary_sha = identity_binary_sha
                .as_deref()
                .ok_or("device identity receipt is missing `binarySha256`")?;
            stage_and_activate_device(home, resolved, &archive_bytes, expected_binary_sha)?
        }
        PackageRole::Library => stage_and_activate_library(home, resolved, &archive_bytes, force)?,
    };

    let version_record = InstalledVersionRecord {
        version: resolved.release.version.clone(),
        tag: resolved.release.tag.clone(),
        faber: identity.faber.clone(),
        protocol_version: identity.protocol_version,
        schema_versions: identity.schema_versions.clone(),
        commit: (!identity.commit.trim().is_empty()).then(|| identity.commit.trim().to_owned()),
        target_triple: resolved.selected_triple.clone(),
        archive_sha256: actual_archive_sha,
        binary_sha256: identity_binary_sha,
    };
    let receipt = build_updated_receipt(existing, resolved, target, provider, version_record)?;
    write_receipt(home, &receipt)?;

    Ok(InstallSummary {
        package: resolved.spec.canonical_name(),
        role: resolved.role,
        version: resolved.release.version.clone(),
        previous_version,
        active_path,
        versioned_path,
        reused_local: false,
    })
}

/// Reuse an already-installed versioned artifact on disk when its integrity and capabilities pass.
fn try_reuse_local_version(
    home: &Path,
    existing: Option<&ReleaseReceipt>,
    resolved: &ResolvedRelease,
    force: bool,
    verify_emitter: &dyn Fn(&Path, &str) -> Result<(), String>,
) -> Result<Option<InstallSummary>, String> {
    let Some(receipt) = existing else {
        return Ok(None);
    };
    let Some(record) = receipt
        .installed_versions
        .iter()
        .find(|item| item.version == resolved.release.version && item.tag == resolved.release.tag)
        .cloned()
    else {
        return Ok(None);
    };
    let Some(versioned_path) = receipt.versioned_path(home, &record.version) else {
        return Ok(None);
    };
    let Some(active_path) = receipt.active_path(home) else {
        return Ok(None);
    };
    let Some(relative_target) = receipt.relative_target_name(&record.version) else {
        return Ok(None);
    };

    match receipt.role {
        PackageRole::Emitter => {
            if !versioned_path.is_file() {
                return Ok(None);
            }
            let Some(expected_sha) = record.binary_sha256.as_deref() else {
                return Ok(None);
            };
            if sha256_file_hex(&versioned_path).ok().as_deref() != Some(expected_sha) {
                return Ok(None);
            }
            let Some(target) = receipt.target.as_deref() else {
                return Ok(None);
            };
            if verify_emitter(&versioned_path, target).is_err() {
                return Ok(None);
            }
            check_activation_destination(
                home,
                ActivationSlot::Emitter { target },
                &receipt.package,
                force,
            )?;
            let link_name = emitter_active_name(target);
            point_relative_symlink(&home.join("emitters"), &link_name, &relative_target)?;
        }
        PackageRole::Device => {
            if !versioned_path.is_file() {
                return Ok(None);
            }
            let Some(expected_sha) = record.binary_sha256.as_deref() else {
                return Ok(None);
            };
            if sha256_file_hex(&versioned_path).ok().as_deref() != Some(expected_sha) {
                return Ok(None);
            }
            let Some(target) = receipt.target.as_deref() else {
                return Ok(None);
            };
            check_activation_destination(
                home,
                ActivationSlot::Device { target },
                &receipt.package,
                force,
            )?;
            let link_name = device_active_name(target);
            point_relative_symlink(&home.join("devices"), &link_name, &relative_target)?;
        }
        PackageRole::Library => {
            if !versioned_path.is_dir() || !versioned_path.join("faber.toml").is_file() {
                return Ok(None);
            }
            check_activation_destination(
                home,
                ActivationSlot::Library {
                    owner: &receipt.owner,
                    package: &receipt.name,
                },
                &receipt.package,
                force,
            )?;
            let owner_dir = home.join("libraries").join(format!("@{}", receipt.owner));
            point_relative_symlink(&owner_dir, &receipt.name, &relative_target)?;
        }
    }

    let previous_version = Some(receipt.active_version.clone());
    let updated = build_updated_receipt(
        Some(receipt.clone()),
        resolved,
        receipt.target.clone(),
        receipt.provider.clone(),
        record,
    )?;
    write_receipt(home, &updated)?;
    Ok(Some(InstallSummary {
        package: updated.package,
        role: updated.role,
        version: updated.active_version,
        previous_version,
        active_path,
        versioned_path,
        reused_local: true,
    }))
}

/// Merge a newly activated version record into an existing (or fresh) [`ReleaseReceipt`].
fn build_updated_receipt(
    existing: Option<ReleaseReceipt>,
    resolved: &ResolvedRelease,
    target: Option<String>,
    provider: Option<String>,
    record: InstalledVersionRecord,
) -> Result<ReleaseReceipt, String> {
    let mut versions = existing
        .map(|receipt| receipt.installed_versions)
        .unwrap_or_default();
    versions.retain(|item| item.version != record.version);
    versions.push(record.clone());
    versions.sort_by(|a, b| {
        let va = Version::parse(&a.version).ok();
        let vb = Version::parse(&b.version).ok();
        va.cmp(&vb).then_with(|| a.version.cmp(&b.version))
    });
    let installed_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|err| err.to_string())?
        .as_secs();
    Ok(ReleaseReceipt {
        schema_version: SCHEMA_VERSION,
        package: resolved.spec.canonical_name(),
        owner: resolved.spec.owner.clone(),
        name: resolved.spec.package.clone(),
        component: resolved.component.clone(),
        role: resolved.role,
        target,
        provider,
        active_version: record.version,
        origin: resolved.origin,
        release_repo: resolved.release_repo.clone(),
        tag: record.tag,
        faber: record.faber,
        protocol_version: record.protocol_version,
        schema_versions: record.schema_versions,
        installed_versions: versions,
        installed_at,
    })
}

/// Install a scoped `@owner/package[@ver]` release package into `home` (typically `~/.faber`).
///
/// # Errors
/// Returns an error when resolution, compatibility filtering, checksum/identity verification,
/// capabilities validation, or activation fails.
pub fn install_scoped(
    home: &Path,
    spec: &ScopedSpec,
    compat: &FaberCompatibility,
    options: &InstallOptions<'_>,
    transport: &mut dyn RegistryTransport,
    verify_emitter: &dyn Fn(&Path, &str) -> Result<(), String>,
) -> Result<ScopedInstallOutcome, String> {
    if !home.is_absolute() {
        return Err("library home must be absolute".to_owned());
    }
    let _lock = super::local_install::mutation_lock(home)?;
    let triple: Option<&str> = options.host_triple.or(host_triple());
    match resolve_scoped(spec, compat, triple, options.base_url, transport)? {
        ResolveOutcome::FallbackToSource(github_spec) => {
            Ok(ScopedInstallOutcome::FallbackToSource(github_spec))
        }
        ResolveOutcome::Release(resolved) => {
            let summary = install_resolved_locked(
                home,
                &resolved,
                compat,
                options.force,
                transport,
                verify_emitter,
            )?;
            Ok(ScopedInstallOutcome::Installed(summary))
        }
    }
}

/// Update one installed scoped package to the highest release compatible with `compat`.
///
/// # Errors
/// Returns an error if the package is not installed, no compatible release is found, or
/// verification/activation fails (preserving the prior active link).
pub fn update_scoped(
    home: &Path,
    package: &str,
    compat: &FaberCompatibility,
    options: &InstallOptions<'_>,
    transport: &mut dyn RegistryTransport,
    verify_emitter: &dyn Fn(&Path, &str) -> Result<(), String>,
) -> Result<InstallSummary, String> {
    if !home.is_absolute() {
        return Err("library home must be absolute".to_owned());
    }
    let _lock = super::local_install::mutation_lock(home)?;
    let spec = ScopedSpec::parse(package)?;
    let existing = read_receipt(home, &spec.owner, &spec.package)?.ok_or_else(|| {
        format!(
            "scoped package `{}` is not installed",
            spec.canonical_name()
        )
    })?;
    let unpinned = ScopedSpec {
        owner: existing.owner,
        package: existing.name,
        version: None,
    };
    let triple: Option<&str> = options.host_triple.or(host_triple());
    match resolve_scoped(&unpinned, compat, triple, options.base_url, transport)? {
        ResolveOutcome::Release(resolved) => {
            install_resolved_locked(home, &resolved, compat, true, transport, verify_emitter)
        }
        ResolveOutcome::FallbackToSource(_) => Err(format!(
            "cannot update `{}`: no release catalog or identity-backed releases found",
            unpinned.canonical_name()
        )),
    }
}

/// Remove a scoped release package, its managed active link (if still owned by this package),
/// all its installed versioned binaries/directories, and its receipt.
///
/// Never removes `~/.faber/development-links/` or an unmanaged file at the active path.
///
/// # Errors
/// Returns an error if the receipt is missing or a filesystem removal fails.
pub fn remove_scoped(home: &Path, package: &str) -> Result<(), String> {
    if !home.is_absolute() {
        return Err("library home must be absolute".to_owned());
    }
    let _lock = super::local_install::mutation_lock(home)?;
    let spec = ScopedSpec::parse(package)?;
    let receipt = read_receipt(home, &spec.owner, &spec.package)?.ok_or_else(|| {
        format!(
            "scoped package `{}` is not installed",
            spec.canonical_name()
        )
    })?;

    // Unlink active slot only when it still points to one of this package's versioned targets.
    if let Some(active) = receipt.active_path(home)
        && let Some(link_target) = read_active_target(&active)
    {
        let owned_by_receipt = receipt.installed_versions.iter().any(|item| {
            receipt
                .relative_target_name(&item.version)
                .is_some_and(|expected| link_target == Path::new(&expected))
        }) || receipt
            .relative_target_name(&receipt.active_version)
            .is_some_and(|expected| link_target == Path::new(&expected));
        if owned_by_receipt {
            remove_active_slot(&active)?;
        }
    }

    // Remove all installed versioned artifacts recorded for this package.
    let mut versions: Vec<String> = receipt
        .installed_versions
        .iter()
        .map(|item| item.version.clone())
        .collect();
    if !versions.contains(&receipt.active_version) {
        versions.push(receipt.active_version.clone());
    }
    for version in versions {
        let Some(path) = receipt.versioned_path(home, &version) else {
            continue;
        };
        match fs::symlink_metadata(&path) {
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(format!("cannot inspect {}: {err}", path.display())),
            Ok(meta) => {
                if meta.file_type().is_dir() {
                    fs::remove_dir_all(&path)
                        .map_err(|err| format!("cannot remove {}: {err}", path.display()))?;
                } else {
                    fs::remove_file(&path)
                        .map_err(|err| format!("cannot remove {}: {err}", path.display()))?;
                }
            }
        }
    }

    let receipt_file = receipt_path(home, &receipt.owner, &receipt.name);
    match fs::remove_file(&receipt_file) {
        Ok(()) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(format!("cannot remove {}: {err}", receipt_file.display())),
    }
    // Prune empty owner directories best-effort.
    if receipt.role == PackageRole::Library {
        let owner_lib_dir = home.join("libraries").join(format!("@{}", receipt.owner));
        fs::remove_dir(&owner_lib_dir).ok();
    }
    if let Some(owner_dir) = receipt_file.parent() {
        fs::remove_dir(owner_dir).ok();
    }
    Ok(())
}

/// Synchronize all installed scoped packages to a version compatible with `compat`.
///
/// Designed for Phase 3 (`faber update` / version switching):
/// - Skips targets overridden by `~/.faber/development-links/`.
/// - If the currently active version is already compatible and intact on disk, leaves it untouched
///   with zero network calls.
/// - Otherwise checks locally cached versions in `receipt.installed_versions` on disk first; if a
///   cached version matches `compat`, atomically flips the relative link offline with zero
///   downloads (enabling instant offline downgrades!).
/// - Otherwise resolves and downloads the highest compatible release from the catalog or repository
///   releases, verifying digests and capabilities before flipping the link.
/// - Records per-package failures without aborting remaining packages.
///
/// # Errors
/// Returns an error only if `home` is invalid, the lock cannot be acquired, or receipts cannot be read.
pub fn sync_installed_packages_for_faber(
    home: &Path,
    compat: &FaberCompatibility,
    options: &InstallOptions<'_>,
    transport: &mut dyn RegistryTransport,
    verify_emitter: &dyn Fn(&Path, &str) -> Result<(), String>,
) -> Result<Vec<PackageSyncReport>, String> {
    if !home.is_absolute() {
        return Err("library home must be absolute".to_owned());
    }
    let _lock = super::local_install::mutation_lock(home)?;
    let receipts = list_installed(home)?;
    let triple: Option<&str> = options.host_triple.or(host_triple());
    let mut reports = Vec::with_capacity(receipts.len());

    for receipt in receipts {
        if receipt.role == PackageRole::Emitter
            && let Some(target) = receipt.target.as_deref()
            && has_dev_link(home, target)
        {
            reports.push(PackageSyncReport {
                package: receipt.package,
                status: PackageSyncStatus::SkippedDevLink {
                    target: target.to_owned(),
                },
            });
            continue;
        }
        if receipt.role == PackageRole::Device
            && let Some(target) = receipt.target.as_deref()
            && has_device_dev_link(home, target)
        {
            reports.push(PackageSyncReport {
                package: receipt.package,
                status: PackageSyncStatus::SkippedDevLink {
                    target: target.to_owned(),
                },
            });
            continue;
        }
        if is_active_version_compatible(home, &receipt, compat, verify_emitter) {
            reports.push(PackageSyncReport {
                package: receipt.package,
                status: PackageSyncStatus::UpToDate {
                    version: receipt.active_version,
                },
            });
            continue;
        }
        if let Ok(switched) = try_offline_local_switch(home, &receipt, compat, verify_emitter) {
            reports.push(PackageSyncReport {
                package: receipt.package,
                status: switched,
            });
            continue;
        }
        let spec = ScopedSpec {
            owner: receipt.owner.clone(),
            package: receipt.name.clone(),
            version: None,
        };
        let status = match resolve_scoped(&spec, compat, triple, options.base_url, transport) {
            Ok(ResolveOutcome::Release(resolved)) => {
                match install_resolved_locked(
                    home,
                    &resolved,
                    compat,
                    true,
                    transport,
                    verify_emitter,
                ) {
                    Ok(summary) => classify_sync_summary(&receipt.active_version, &summary),
                    Err(reason) => PackageSyncStatus::Failed { reason },
                }
            }
            Ok(ResolveOutcome::FallbackToSource(_)) => PackageSyncStatus::Failed {
                reason: format!(
                    "package `{}` has no published release catalog or identity-backed releases",
                    receipt.package
                ),
            },
            Err(remote_err) => PackageSyncStatus::Failed { reason: remote_err },
        };
        reports.push(PackageSyncReport {
            package: receipt.package,
            status,
        });
    }
    Ok(reports)
}

/// Classify a successful sync activation into `UpToDate`, `SwitchedLocal`, or `Updated`.
fn classify_sync_summary(previous: &str, summary: &InstallSummary) -> PackageSyncStatus {
    if summary.reused_local {
        if previous == summary.version {
            PackageSyncStatus::UpToDate {
                version: summary.version.clone(),
            }
        } else {
            PackageSyncStatus::SwitchedLocal {
                from: previous.to_owned(),
                to: summary.version.clone(),
            }
        }
    } else {
        PackageSyncStatus::Updated {
            from: previous.to_owned(),
            to: summary.version.clone(),
        }
    }
}

/// Check whether `receipt.active_version` is already compatible with `compat`, intact on disk,
/// and pointed to by its managed relative active link.
fn is_active_version_compatible(
    home: &Path,
    receipt: &ReleaseReceipt,
    compat: &FaberCompatibility,
    verify_emitter: &dyn Fn(&Path, &str) -> Result<(), String>,
) -> bool {
    let Some(record) = receipt
        .installed_versions
        .iter()
        .find(|item| item.version == receipt.active_version)
    else {
        return false;
    };
    let Ok(ver) = Version::parse(&record.version) else {
        return false;
    };
    if check_release_compatibility(
        receipt.role,
        &ver,
        &record.faber,
        record.protocol_version,
        &record.schema_versions,
        compat,
    )
    .is_err()
    {
        return false;
    }
    let Some(versioned_path) = receipt.versioned_path(home, &record.version) else {
        return false;
    };
    let Some(active_path) = receipt.active_path(home) else {
        return false;
    };
    let Some(expected_target) = receipt.relative_target_name(&record.version) else {
        return false;
    };
    if read_active_target(&active_path).as_deref() != Some(Path::new(&expected_target)) {
        return false;
    }
    match receipt.role {
        PackageRole::Emitter => {
            let Some(expected_sha) = record.binary_sha256.as_deref() else {
                return false;
            };
            let Some(target) = receipt.target.as_deref() else {
                return false;
            };
            versioned_path.is_file()
                && sha256_file_hex(&versioned_path).ok().as_deref() == Some(expected_sha)
                && verify_emitter(&versioned_path, target).is_ok()
        }
        PackageRole::Device => {
            let Some(expected_sha) = record.binary_sha256.as_deref() else {
                return false;
            };
            versioned_path.is_file()
                && sha256_file_hex(&versioned_path).ok().as_deref() == Some(expected_sha)
        }
        PackageRole::Library => {
            versioned_path.is_dir() && versioned_path.join("faber.toml").is_file()
        }
    }
}

/// Offline fallback during sync: switch to the highest compatible already-installed local version.
fn try_offline_local_switch(
    home: &Path,
    receipt: &ReleaseReceipt,
    compat: &FaberCompatibility,
    verify_emitter: &dyn Fn(&Path, &str) -> Result<(), String>,
) -> Result<PackageSyncStatus, String> {
    let mut best: Option<(Version, InstalledVersionRecord)> = None;
    for record in &receipt.installed_versions {
        let Ok(ver) = Version::parse(&record.version) else {
            continue;
        };
        if check_release_compatibility(
            receipt.role,
            &ver,
            &record.faber,
            record.protocol_version,
            &record.schema_versions,
            compat,
        )
        .is_err()
        {
            continue;
        }
        let Some(versioned_path) = receipt.versioned_path(home, &record.version) else {
            continue;
        };
        match receipt.role {
            PackageRole::Emitter => {
                let Some(expected_sha) = record.binary_sha256.as_deref() else {
                    continue;
                };
                if !versioned_path.is_file()
                    || sha256_file_hex(&versioned_path).ok().as_deref() != Some(expected_sha)
                {
                    continue;
                }
                let Some(target) = receipt.target.as_deref() else {
                    continue;
                };
                if verify_emitter(&versioned_path, target).is_err() {
                    continue;
                }
            }
            PackageRole::Device => {
                let Some(expected_sha) = record.binary_sha256.as_deref() else {
                    continue;
                };
                if !versioned_path.is_file()
                    || sha256_file_hex(&versioned_path).ok().as_deref() != Some(expected_sha)
                {
                    continue;
                }
            }
            PackageRole::Library => {
                if !versioned_path.is_dir() || !versioned_path.join("faber.toml").is_file() {
                    continue;
                }
            }
        }
        if best.as_ref().is_none_or(|(current, _)| ver > *current) {
            best = Some((ver, record.clone()));
        }
    }
    let Some((_, selected)) = best else {
        return Err(format!(
            "no locally cached compatible version of `{}` for {}",
            receipt.package,
            compat.summary()
        ));
    };
    let Some(relative_target) = receipt.relative_target_name(&selected.version) else {
        return Err("invalid receipt target/provider".to_owned());
    };
    match receipt.role {
        PackageRole::Emitter => {
            let target = receipt.target.as_deref().ok_or("missing emitter target")?;
            check_activation_destination(
                home,
                ActivationSlot::Emitter { target },
                &receipt.package,
                true,
            )?;
            point_relative_symlink(
                &home.join("emitters"),
                &emitter_active_name(target),
                &relative_target,
            )?;
        }
        PackageRole::Device => {
            let target = receipt.target.as_deref().ok_or("missing device target")?;
            check_activation_destination(
                home,
                ActivationSlot::Device { target },
                &receipt.package,
                true,
            )?;
            point_relative_symlink(
                &home.join("devices"),
                &device_active_name(target),
                &relative_target,
            )?;
        }
        PackageRole::Library => {
            check_activation_destination(
                home,
                ActivationSlot::Library {
                    owner: &receipt.owner,
                    package: &receipt.name,
                },
                &receipt.package,
                true,
            )?;
            let owner_dir = home.join("libraries").join(format!("@{}", receipt.owner));
            point_relative_symlink(&owner_dir, &receipt.name, &relative_target)?;
        }
    }
    let previous = receipt.active_version.clone();
    let mut updated = receipt.clone();
    updated.active_version.clone_from(&selected.version);
    updated.tag.clone_from(&selected.tag);
    updated.faber.clone_from(&selected.faber);
    updated.protocol_version = selected.protocol_version;
    updated
        .schema_versions
        .clone_from(&selected.schema_versions);
    write_receipt(home, &updated)?;
    if previous == selected.version {
        Ok(PackageSyncStatus::UpToDate {
            version: selected.version,
        })
    } else {
        Ok(PackageSyncStatus::SwitchedLocal {
            from: previous,
            to: selected.version,
        })
    }
}
