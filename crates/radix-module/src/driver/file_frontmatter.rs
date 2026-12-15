//! Parsed source-file metadata, independent of delimiter and language parsing.
//!
//! `frontmatter::split_frontmatter` supplies TOML text without `+++` lines;
//! `parse_file_frontmatter` turns it into an owned table. Unknown keys and values
//! are preserved for tooling rather than rejected by a compiler-owned schema.
//! Accessors borrow strings without validating locale ids, targets, versions,
//! or paths; most treat absent and wrongly typed values alike. `locale_result`
//! preserves that distinction so reader selection can reject malformed metadata.
//!
//! `source::peel_raw_source` combines splitting and parsing before lexing and maps
//! failures into source-load errors. Package validation lives in `radix-program`.
//! This module performs no file access or diagnostic emission; only TOML syntax
//! errors are returned here. Serialization exposes the table, not its delimiters.
//! The table retains decoded values, not TOML comments, whitespace, quoting, or
//! source offsets; preserving the original metadata text is the caller's job.

use serde::Serialize;
use std::ops::Deref;

/// Owned TOML metadata from a source file's optional `+++` block.
///
/// No schema is imposed: unknown keys survive cloning and serialization. String
/// accessors return `None` for missing keys or wrong types at any nesting level,
/// except `locale_result`, which distinguishes a non-string locale. Empty strings
/// are returned unchanged. Shared table access is also available through `Deref`.
/// `Default` and `new` produce the same empty table; neither records whether a
/// frontmatter block existed. That distinction belongs to `PeeledSource::frontmatter`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FileFrontmatter(toml::Table);

impl FileFrontmatter {
    /// Create an empty table, also used for an explicitly empty metadata block.
    #[must_use]
    pub fn new() -> Self {
        Self(toml::Table::new())
    }

    /// Take ownership of an existing table without validating its keys or values.
    ///
    /// This also restores metadata decoded from an analyzed-HIR package artifact;
    /// no source text, delimiter spelling, or source offsets are reconstructed.
    #[must_use]
    pub fn from_table(table: toml::Table) -> Self {
        Self(table)
    }

    /// Borrow the complete table, including keys not covered by named accessors.
    #[must_use]
    pub fn as_table(&self) -> &toml::Table {
        &self.0
    }

    /// Borrow the top-level `group` string used by module grouping, if well typed.
    ///
    /// Package naming may split and sanitize this spelling; this accessor does neither.
    #[must_use]
    pub fn group(&self) -> Option<&str> {
        self.get_str("group")
    }

    /// Borrow the top-level `sectio` string used for test-suite selection, if well typed.
    #[must_use]
    pub fn sectio(&self) -> Option<&str> {
        self.get_str("sectio")
    }

    /// Borrow the top-level reader-locale spelling, without resolving a pack.
    ///
    /// `None` covers both absence and a non-string value. Use `locale_result`
    /// when that distinction must produce a reader-selection error.
    #[must_use]
    pub fn locale(&self) -> Option<&str> {
        self.get_str("locale")
    }

    /// Inspect `locale` without conflating malformed metadata with absence.
    ///
    /// Returns `Some(Ok(value))` for a string, including an empty one,
    /// `Some(Err(()))` for any other TOML type, and `None` only for an absent key.
    /// A string result does not establish that the locale exists or can be loaded.
    /// `Err(())` is a type-mismatch marker, not a TOML parse failure: parsing has
    /// already accepted the value. The driver decides whether to diagnose it.
    #[must_use]
    pub fn locale_result(&self) -> Option<Result<&str, ()>> {
        match self.0.get("locale") {
            Some(toml::Value::String(s)) => Some(Ok(s.as_str())),
            Some(_) => Some(Err(())),
            None => None,
        }
    }

    /// Borrow the top-level Faber `edition` spelling without validating against [`crate::diagnostics::Edition`].
    ///
    /// `None` covers both absence and a non-string value. Use [`Self::edition_result`]
    /// when that distinction must produce an edition-resolution error.
    #[must_use]
    pub fn edition(&self) -> Option<&str> {
        self.get_str("edition")
    }

    /// Inspect top-level `edition` without conflating malformed metadata with absence.
    ///
    /// Returns `Some(Ok(value))` for a string, including an empty one,
    /// `Some(Err(()))` for any other TOML type, and `None` only for an absent key.
    #[must_use]
    pub fn edition_result(&self) -> Option<Result<&str, ()>> {
        match self.0.get("edition") {
            Some(toml::Value::String(s)) => Some(Ok(s.as_str())),
            Some(_) => Some(Err(())),
            None => None,
        }
    }

    /// Borrow the top-level `faber` compiler version requirement without parsing it.
    ///
    /// `None` covers both absence and a non-string value. Use [`Self::faber_version_result`]
    /// when that distinction must produce a version-validation error.
    #[must_use]
    pub fn faber_version(&self) -> Option<&str> {
        self.get_str("faber")
    }

    /// Inspect top-level `faber` without conflating malformed metadata with absence.
    ///
    /// Returns `Some(Ok(value))` for a string, including an empty one,
    /// `Some(Err(()))` for any other TOML type, and `None` only for an absent key.
    #[must_use]
    pub fn faber_version_result(&self) -> Option<Result<&str, ()>> {
        match self.0.get("faber") {
            Some(toml::Value::String(s)) => Some(Ok(s.as_str())),
            Some(_) => Some(Err(())),
            None => None,
        }
    }

    /// Inspect top-level `[routes]` alias table without conflating malformed metadata with absence.
    ///
    /// Returns `None` when `[routes]` is absent, `Some(Ok(map))` when every entry is a valid
    /// non-reserved prefix mapped to a canonical `@owner/pkg[/subpath]` scope, and
    /// `Some(Err(reason))` for wrong TOML types, reserved keys, or malformed target scopes.
    #[must_use]
    pub fn routes_result(&self) -> Option<Result<std::collections::BTreeMap<String, String>, String>> {
        let value = self.0.get("routes")?;
        let Some(table) = value.as_table() else {
            return Some(Err(
                "frontmatter [routes] must be a TOML table mapping prefixes to '@owner/pkg' scopes".to_owned(),
            ));
        };
        let mut out = std::collections::BTreeMap::new();
        for (key, val) in table {
            let Some(target) = val.as_str() else {
                return Some(Err(format!(
                    "frontmatter [routes] entry '{key}' must be a string target like '@owner/pkg'"
                )));
            };
            if !crate::semantic::passes::routes::route_alias_key_is_valid(key) {
                return Some(Err(format!("frontmatter [routes] key '{key}' is reserved or invalid")));
            }
            if !crate::semantic::passes::routes::route_alias_target_is_valid(target) {
                return Some(Err(format!(
                    "frontmatter [routes] target '{target}' for '{key}' must be a canonical scope like '@owner/pkg'"
                )));
            }
            out.insert(key.clone(), target.to_owned());
        }
        Some(Ok(out))
    }

    /// Borrow `[build].target` without checking target identity or availability.
    #[must_use]
    pub fn build_target(&self) -> Option<&str> {
        self.table_str("build", "target")
    }

    /// Borrow `[build].kind` without validating the package build mode.
    #[must_use]
    pub fn build_kind(&self) -> Option<&str> {
        self.table_str("build", "kind")
    }

    /// Borrow `[package].name` without validating package naming rules.
    #[must_use]
    pub fn package_name(&self) -> Option<&str> {
        self.table_str("package", "name")
    }

    /// Borrow `[package].version` without parsing a version or version requirement.
    #[must_use]
    pub fn package_version(&self) -> Option<&str> {
        self.table_str("package", "version")
    }

    /// Borrow `[paths].source` as authored, without resolving or checking the path.
    #[must_use]
    pub fn paths_source(&self) -> Option<&str> {
        self.table_str("paths", "source")
    }

    /// Borrow `[paths].entry` as authored, without resolving or checking the path.
    #[must_use]
    pub fn paths_entry(&self) -> Option<&str> {
        self.table_str("paths", "entry")
    }

    /// Borrow `[dependentia.<name>].via` for the exact dependency table key.
    ///
    /// `name` is one key, not a dotted table path. The returned string is neither
    /// resolved nor checked for existence; missing or non-string values yield `None`.
    #[must_use]
    pub fn dependentia_via(&self, name: &str) -> Option<&str> {
        self.nested_table_str(&["dependentia", name], "via")
    }

    /// Copy the string members of `[probanda].tags` in authored array order.
    ///
    /// Non-string members are skipped; duplicates and empty strings are retained.
    /// Returns an empty vector if the table or array is missing, wrongly typed,
    /// empty, or contains no strings. This does not validate tag syntax.
    #[must_use]
    pub fn probanda_tags(&self) -> Vec<String> {
        self.table("probanda")
            .and_then(|table| table.get("tags"))
            .and_then(|value| value.as_array())
            .map(|tags| {
                tags.iter()
                    .filter_map(|value| value.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Return the first string member accepted by `probanda_tags`, if any.
    ///
    /// Earlier non-string members do not prevent a later string from being
    /// selected. An empty string is still `Some`; no usable member yields `None`.
    #[must_use]
    pub fn probanda_first_tag(&self) -> Option<String> {
        self.table("probanda")?
            .get("tags")?
            .as_array()?
            .iter()
            .find_map(|value| value.as_str().map(str::to_owned))
    }

    /// Shared permissive lookup: a wrong type has the same result as a missing key.
    fn get_str(&self, key: &str) -> Option<&str> {
        self.0.get(key).and_then(toml::Value::as_str)
    }

    /// Require a table before descending, rather than coercing other TOML values.
    fn table(&self, key: &str) -> Option<&toml::Table> {
        self.0.get(key).and_then(toml::Value::as_table)
    }

    /// Borrow one string from a top-level table without interpreting its spelling.
    fn table_str(&self, table_key: &str, field: &str) -> Option<&str> {
        self.table(table_key)
            .and_then(|table| table.get(field))
            .and_then(toml::Value::as_str)
    }

    /// Follow literal table keys; an empty path or any missing/wrongly typed
    /// component yields `None`. Dots within a key do not introduce more levels.
    fn nested_table_str(&self, path: &[&str], field: &str) -> Option<&str> {
        let mut table = self.table(path.first()?)?;
        for segment in &path[1..] {
            table = table.get(*segment)?.as_table()?;
        }
        table.get(field)?.as_str()
    }
}

impl Deref for FileFrontmatter {
    /// The decoded table itself, allowing read-only TOML lookups for arbitrary keys.
    type Target = toml::Table;

    /// Borrow metadata without cloning or applying the named accessors' type filters.
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Serialize for FileFrontmatter {
    /// Serialize the table directly, without a wrapper field or frontmatter delimiters.
    ///
    /// # Errors
    ///
    /// Forwards errors from the chosen serializer; no TOML schema check is added.
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        self.0.serialize(serializer)
    }
}

/// Parse delimiter-free TOML text into an owned, schema-free metadata table.
///
/// The caller must remove the `+++` lines first. Empty or whitespace-only input
/// returns an empty [`FileFrontmatter`]; other input uses TOML table decoding.
/// Unknown keys and type-mismatched tooling fields are accepted, not diagnosed.
/// The resulting table owns its data independently of `text`. Re-serializing it
/// does not recover the source's TOML formatting or comments.
///
/// # Errors
///
/// Returns a TOML deserialization error for invalid TOML or input that cannot be
/// decoded as a table. No locale loading, path resolution, or file I/O occurs.
pub fn parse_file_frontmatter(text: &str) -> Result<FileFrontmatter, toml::de::Error> {
    if text.trim().is_empty() {
        return Ok(FileFrontmatter::new());
    }
    toml::from_str(text).map(FileFrontmatter)
}

/// A `major.minor.patch` Faber toolchain version triple.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FaberVersion {
    /// Major version component.
    pub major: u64,
    /// Minor version component.
    pub minor: u64,
    /// Patch version component.
    pub patch: u64,
}

impl FaberVersion {
    /// Construct a version triple directly.
    #[must_use]
    pub const fn new(major: u64, minor: u64, patch: u64) -> Self {
        Self { major, minor, patch }
    }

    /// Parse a strict `major.minor.patch` decimal version (no whitespace, signs, or leading zeros).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        let mut parts = raw.split('.');
        let major = parse_semver_component(parts.next()?)?;
        let minor = parse_semver_component(parts.next()?)?;
        let patch = parse_semver_component(parts.next()?)?;
        if parts.next().is_some() {
            return None;
        }
        Some(Self { major, minor, patch })
    }

    /// Parse a compiler toolchain version string, ignoring any `-prerelease` or `+build` suffix.
    #[must_use]
    pub fn parse_toolchain(raw: &str) -> Option<Self> {
        let core = raw.trim().split(['-', '+']).next()?;
        Self::parse(core)
    }
}

impl std::fmt::Display for FaberVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

fn parse_semver_component(part: &str) -> Option<u64> {
    if part.is_empty() || !part.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    if part.len() > 1 && part.starts_with('0') {
        return None;
    }
    part.parse::<u64>().ok()
}

/// Frontmatter `faber` compiler version constraint expressed in Faber range syntax.
///
/// - `"1.34.0"` matches only `1.34.0` (exact pin).
/// - `"1.34.0 ‥ ∞"` or `"1.34.0 … ∞"` matches `>= 1.34.0` (minimum version, all future versions).
/// - `"1.34.0 ‥ 2.0.0"` matches `1.34.0 <= v < 2.0.0` (half-open range; requires `lower < upper`).
/// - `"1.34.0 … 1.38.0"` matches `1.34.0 <= v <= 1.38.0` (inclusive range; requires `lower <= upper`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FaberVersionReq {
    /// Exact single version (`v == expected`).
    Exact(FaberVersion),
    /// Minimum version and all future versions (`v >= lower`).
    AtLeast(FaberVersion),
    /// Half-open range (`lower <= v < upper`).
    HalfOpen { lower: FaberVersion, upper: FaberVersion },
    /// Closed inclusive range (`lower <= v <= upper`).
    Inclusive { lower: FaberVersion, upper: FaberVersion },
}

impl FaberVersionReq {
    /// Parse a Faber version constraint string.
    ///
    /// Whitespace around `‥` (`U+2025`) or `…` (`U+2026`) is optional. ASCII `..` / `...`,
    /// reversed or empty ranges, and unbounded lower bounds return `None`.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        if let Some((lo, hi)) = trimmed.split_once('‥') {
            if hi.contains('‥') || hi.contains('…') {
                return None;
            }
            let lower = FaberVersion::parse(lo.trim())?;
            let hi_trimmed = hi.trim();
            if hi_trimmed == "∞" {
                return Some(Self::AtLeast(lower));
            }
            let upper = FaberVersion::parse(hi_trimmed)?;
            if lower >= upper {
                return None;
            }
            return Some(Self::HalfOpen { lower, upper });
        }
        if let Some((lo, hi)) = trimmed.split_once('…') {
            if hi.contains('…') || hi.contains('‥') {
                return None;
            }
            let lower = FaberVersion::parse(lo.trim())?;
            let hi_trimmed = hi.trim();
            if hi_trimmed == "∞" {
                return Some(Self::AtLeast(lower));
            }
            let upper = FaberVersion::parse(hi_trimmed)?;
            if lower > upper {
                return None;
            }
            return Some(Self::Inclusive { lower, upper });
        }
        FaberVersion::parse(trimmed).map(Self::Exact)
    }

    /// Return whether `version` satisfies this constraint.
    #[must_use]
    pub const fn matches(self, version: FaberVersion) -> bool {
        match self {
            Self::Exact(expected) => {
                version.major == expected.major && version.minor == expected.minor && version.patch == expected.patch
            }
            Self::AtLeast(lower) => cmp_version(version, lower).is_ge(),
            Self::HalfOpen { lower, upper } => {
                cmp_version(version, lower).is_ge() && cmp_version(version, upper).is_lt()
            }
            Self::Inclusive { lower, upper } => {
                cmp_version(version, lower).is_ge() && cmp_version(version, upper).is_le()
            }
        }
    }
}

const fn cmp_version(left: FaberVersion, right: FaberVersion) -> std::cmp::Ordering {
    if left.major != right.major {
        return if left.major < right.major {
            std::cmp::Ordering::Less
        } else {
            std::cmp::Ordering::Greater
        };
    }
    if left.minor != right.minor {
        return if left.minor < right.minor {
            std::cmp::Ordering::Less
        } else {
            std::cmp::Ordering::Greater
        };
    }
    if left.patch != right.patch {
        return if left.patch < right.patch {
            std::cmp::Ordering::Less
        } else {
            std::cmp::Ordering::Greater
        };
    }
    std::cmp::Ordering::Equal
}

impl std::fmt::Display for FaberVersionReq {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Exact(version) => write!(f, "{version}"),
            Self::AtLeast(lower) => write!(f, "{lower} ‥ ∞"),
            Self::HalfOpen { lower, upper } => write!(f, "{lower} ‥ {upper}"),
            Self::Inclusive { lower, upper } => write!(f, "{lower} … {upper}"),
        }
    }
}

#[cfg(test)]
#[path = "file_frontmatter_test.rs"]
mod tests;
