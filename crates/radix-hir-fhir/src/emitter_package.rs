//! Validation of the external emitter's version 1 package envelope.
//!
//! This is an in-memory boundary: callers must also confine file access to the
//! transport directory and load each HIR document with `loaded::load_sexp`.

use serde::Deserialize;
use std::collections::HashSet;
use std::path::{Component, Path};

/// The portable subprocess package metadata, independent of compiler analysis.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct EmitterPackage {
    pub version: u32,
    #[serde(deserialize_with = "required_option")]
    pub manifest: Option<String>,
    #[serde(deserialize_with = "required_option")]
    pub entry: Option<String>,
    pub modules: Vec<EmitterModule>,
    #[serde(deserialize_with = "required_option")]
    pub device: Option<String>,
    /// Optional package-wide test focus and single-inventory summary (`--with-tests`).
    #[serde(default)]
    pub test_focus: Option<EmitterTestFocus>,
}

/// Optional package-wide `only` (`solum`) focus and single-inventory summary.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct EmitterTestFocus {
    /// Whether package-wide `only` (`solum`) focus filtering is active across all units.
    pub focused: bool,
    /// Unique `safe_path`-valid `effective_unit_id()` values carrying at least one `only` case.
    #[serde(default)]
    pub focused_units: Vec<String>,
    /// Total HIR test cases inventoried exactly once across all units in the package.
    pub total_cases: usize,
    /// Number of inventoried test cases carrying the `only` (`solum`) modifier.
    pub focused_cases: usize,
}

/// A module identity and its local and external bindings.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct EmitterModule {
    pub source: String,
    pub segments: Vec<String>,
    pub document: String,
    pub imports: Vec<EmitterImport>,
    pub providers: Vec<EmitterProvider>,
    /// Optional lowercase SHA-256 hex `TransportReuseKey` digest (capability-negotiated).
    #[serde(default)]
    pub module_digest: Option<String>,
    /// Unit classification: `"module"` (default), `"test_section"`, or `"test_file"`.
    #[serde(default = "default_module_kind")]
    pub kind: String,
    /// Relative source path of the owning production module (`"test_section"` only).
    /// Each `"module"` record may own at most one `"test_section"` unit.
    #[serde(default)]
    pub owner: Option<String>,
    /// Optional unique `safe_path`-compliant identity for test units.
    /// May equal this unit's own `source`, but must not collide with any other
    /// module's `source` or `unit_id`.
    #[serde(default)]
    pub unit_id: Option<String>,
}

impl EmitterModule {
    /// Returns the explicit `unit_id` when present, otherwise `source`.
    #[must_use]
    pub fn effective_unit_id(&self) -> &str {
        self.unit_id.as_deref().unwrap_or(&self.source)
    }
}

fn default_module_kind() -> String {
    "module".to_owned()
}

/// A local import edge, named in the source module's namespace.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct EmitterImport {
    pub binding: String,
    pub source: String,
}

/// Coordinates of an externally supplied module (not a filesystem path).
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct EmitterProvider {
    pub binding: String,
    pub selective: bool,
    pub provider: String,
    pub module: Vec<String>,
    pub visibility: String,
}

fn required_option<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::deserialize(deserializer)
}

pub(crate) fn safe_path(path: &str) -> bool {
    !path.is_empty()
        && !path.contains(['\\', ':', '\0'])
        && !Path::new(path).is_absolute()
        && path.split('/').all(|part| {
            !part.is_empty()
                && part != "."
                && part != ".."
                && Path::new(part)
                    .components()
                    .all(|component| matches!(component, Component::Normal(_)))
        })
}

pub(crate) fn is_lower_sha256_hex(digest: &str) -> bool {
    digest.len() == 64
        && digest
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

impl EmitterPackage {
    /// Look up a module record by its [`EmitterModule::effective_unit_id()`].
    pub fn module_by_unit_id(&self, unit_id: &str) -> Option<&EmitterModule> {
        self.modules
            .iter()
            .find(|module| module.effective_unit_id() == unit_id)
    }

    /// Check identities, document paths and local edges before opening documents.
    pub fn validate(&self) -> Result<(), String> {
        if self.version != 1 {
            return Err("unsupported emitter package version".into());
        }
        let mut sources = HashSet::new();
        let mut production_sources = HashSet::new();
        let mut identities = HashSet::new();
        let mut documents = HashSet::new();
        let mut unit_ids = HashSet::new();
        let mut test_section_owners = HashSet::new();
        for module in &self.modules {
            if !safe_path(&module.source) || !safe_path(&module.document) {
                return Err("invalid module path".into());
            }
            if module.segments.iter().any(String::is_empty) {
                return Err("invalid module identity".into());
            }
            if let Some(digest) = &module.module_digest
                && !is_lower_sha256_hex(digest)
            {
                return Err("invalid module digest".into());
            }
            match module.kind.as_str() {
                "module" | "test_file" => {
                    if module.owner.is_some() {
                        return Err("owner is only permitted for test_section units".into());
                    }
                }
                "test_section" => {
                    let Some(owner) = &module.owner else {
                        return Err("test_section unit requires owner".into());
                    };
                    if !safe_path(owner) {
                        return Err("invalid owner path".into());
                    }
                }
                _ => return Err("invalid module kind".into()),
            }
            if let Some(unit_id) = &module.unit_id {
                if !safe_path(unit_id) {
                    return Err("invalid unit id".into());
                }
                if !unit_ids.insert(unit_id.as_str()) {
                    return Err("duplicate unit id".into());
                }
            }
            if !sources.insert(module.source.as_str())
                || !identities.insert(&module.segments)
                || !documents.insert(module.document.as_str())
            {
                return Err("duplicate module identity or document".into());
            }
            if module.kind == "module" {
                production_sources.insert(module.source.as_str());
            }
        }
        if let Some(entry) = &self.entry {
            if !production_sources.contains(entry.as_str()) {
                return Err("entry does not name a module".into());
            }
        }
        if let Some(device) = &self.device {
            if !safe_path(device) || !documents.insert(device.as_str()) {
                return Err("invalid device document".into());
            }
        }
        for module in &self.modules {
            if let Some(unit_id) = &module.unit_id
                && unit_id.as_str() != module.source.as_str()
                && sources.contains(unit_id.as_str())
            {
                return Err("unit id collides with another module source".into());
            }
            if module.kind == "test_section"
                && let Some(owner) = &module.owner
            {
                if !production_sources.contains(owner.as_str()) {
                    return Err("test_section owner does not name a module".into());
                }
                if !test_section_owners.insert(owner.as_str()) {
                    return Err("duplicate test_section owner".into());
                }
            }
            let mut bindings = HashSet::new();
            for edge in &module.imports {
                if edge.binding.is_empty()
                    || !bindings.insert(&edge.binding)
                    || !production_sources.contains(edge.source.as_str())
                {
                    return Err("invalid local import".into());
                }
            }
            // Expanded provider records can originate in different units, so
            // their binding spellings do not share the host module's namespace.
            for provider in &module.providers {
                if provider.binding.is_empty()
                    || provider.provider.is_empty()
                    || provider.module.iter().any(String::is_empty)
                    || !matches!(provider.visibility.as_str(), "public" | "private")
                {
                    return Err("invalid provider binding".into());
                }
            }
        }
        if let Some(focus) = &self.test_focus {
            if focus.focused_cases > focus.total_cases {
                return Err("test_focus focused_cases exceeds total_cases".into());
            }
            if focus.focused_cases > 0 && focus.focused_units.is_empty() {
                return Err("test_focus with focused_cases requires focused_units".into());
            }
            if focus.focused_cases == 0 && !focus.focused_units.is_empty() {
                return Err(
                    "test_focus focused_units must be empty when focused_cases is 0".into(),
                );
            }
            if focus.focused_units.len() > focus.focused_cases {
                return Err("test_focus focused_units exceeds focused_cases".into());
            }
            let effective_ids: HashSet<&str> = self
                .modules
                .iter()
                .map(EmitterModule::effective_unit_id)
                .collect();
            let mut seen_focused = HashSet::new();
            for unit_id in &focus.focused_units {
                if !safe_path(unit_id) {
                    return Err("invalid test_focus unit id".into());
                }
                if !seen_focused.insert(unit_id.as_str()) {
                    return Err("duplicate test_focus unit id".into());
                }
                if !effective_ids.contains(unit_id.as_str()) {
                    return Err("test_focus unit id does not name a module".into());
                }
            }
        }
        Ok(())
    }
}

/// Load every HIR section independently after validating the envelope. The callback
/// receives only validated relative document names; it must enforce filesystem
/// confinement (including symlinks) if it reads from disk. Provider and target
/// closure checks remain the consumer's responsibility. Retained provider failures
/// are refused rather than silently treated as absent. Units are returned in
/// envelope order; their source-identity paths may be basenames and are not
/// suitable for inferring module identity.
pub fn load_units(
    package: &EmitterPackage,
    mut read_document: impl FnMut(&str) -> Result<String, String>,
) -> Result<Vec<crate::loaded::LoadedUnit>, String> {
    package.validate()?;
    package
        .modules
        .iter()
        .map(|module| {
            let document = read_document(&module.document)?;
            let mut section = None;
            let mut start = None;
            let mut offset = 0;
            for line in document.split_inclusive('\n') {
                let header = line.trim_end_matches(['\r', '\n']);
                if header.starts_with("+++ ") {
                    if let Some(begin) = start.take() {
                        if section.replace(&document[begin..offset]).is_some() {
                            return Err("duplicate HIR section".into());
                        }
                    }
                    if header == "+++ sexp hir"
                        || header
                            .strip_prefix("+++ sexp hir sha256:")
                            .is_some_and(is_lower_sha256_hex)
                    {
                        start = Some(offset + line.len());
                    }
                }
                offset += line.len();
            }
            if let Some(begin) = start {
                if section.replace(&document[begin..]).is_some() {
                    return Err("duplicate HIR section".into());
                }
            }
            let hir = section.ok_or_else(|| "missing HIR section".to_owned())?;
            let unit = crate::loaded::load_sexp(hir).map_err(|e| e.to_string())?;
            reject_provider_failures(&unit.provider_units)?;
            Ok(unit)
        })
        .collect()
}

fn reject_provider_failures(
    providers: &std::collections::BTreeMap<String, crate::loaded::LoadedProviderEntry>,
) -> Result<(), String> {
    for (name, provider) in providers {
        match provider {
            crate::loaded::LoadedProviderEntry::Failed { message } => {
                return Err(format!("provider `{name}` failed: {message}"));
            }
            crate::loaded::LoadedProviderEntry::Unit(unit) => {
                reject_provider_failures(&unit.nested)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "emitter_package_test.rs"]
mod tests;
