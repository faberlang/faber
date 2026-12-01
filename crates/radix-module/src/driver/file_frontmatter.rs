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

#[cfg(test)]
#[path = "file_frontmatter_test.rs"]
mod tests;
