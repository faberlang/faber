//! Backward-compatible operation selection for external emitter subprocesses.
//!
//! This selects a protocol verb only; the host owns discovery, subprocess I/O,
//! refusal handling and artifact publication.

/// Select the verb for a request after the plugin's build capability is checked.
pub fn verb(build: bool, distinct_build_verb: bool) -> &'static str {
    if build && distinct_build_verb {
        "build"
    } else {
        "emit"
    }
}

/// Build the structured `E1933` schema/format mismatch diagnostic without re-checking equality.
#[must_use]
pub fn schema_mismatch_diagnostic(
    target: &str,
    tier: &str,
    plugin_schema: u32,
    expected_schema: u32,
    package: bool,
) -> radix_diagnostics::Diagnostic {
    let route = if package { "package" } else { "single-input" };
    radix_diagnostics::Diagnostic::from_id(
        radix_diagnostics::DiagnosticId::EmitterSchemaMismatch,
        schema_mismatch_error(target, tier, plugin_schema, expected_schema, package),
    )
    .with_arg("target", target)
    .with_arg("tier", tier)
    .with_arg("plugin_schema", plugin_schema.to_string())
    .with_arg("host_schema", expected_schema.to_string())
    .with_arg("route", route)
}

/// Check an external plugin's advertised route schema before accepting it.
#[must_use]
pub fn check_schema(
    target: &str,
    tier: &str,
    plugin_schema: u32,
    expected_schema: u32,
    package: bool,
) -> Result<(), radix_diagnostics::Diagnostic> {
    if plugin_schema == expected_schema {
        return Ok(());
    }
    Err(schema_mismatch_diagnostic(
        target,
        tier,
        plugin_schema,
        expected_schema,
        package,
    ))
}

/// Validate a canonical IR feature tag against `^[a-z][a-z0-9-]*-v[1-9][0-9]*$`.
#[must_use]
pub fn valid_feature_tag(tag: &str) -> bool {
    let Some((prefix, version)) = tag.rsplit_once("-v") else {
        return false;
    };
    let prefix_bytes = prefix.as_bytes();
    if prefix_bytes.is_empty() || !prefix_bytes[0].is_ascii_lowercase() {
        return false;
    }
    if !prefix_bytes[1..]
        .iter()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-')
    {
        return false;
    }
    let version_bytes = version.as_bytes();
    if version_bytes.is_empty() || !matches!(version_bytes[0], b'1'..=b'9') {
        return false;
    }
    version_bytes[1..].iter().all(u8::is_ascii_digit)
}

/// One semantic IR feature required by a program, with optional source provenance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequiredFeature {
    pub tag: String,
    pub file: Option<String>,
    pub span: Option<radix_diagnostics::Span>,
}

impl RequiredFeature {
    #[must_use]
    pub fn new(tag: impl Into<String>) -> Self {
        Self {
            tag: tag.into(),
            file: None,
            span: None,
        }
    }

    #[must_use]
    pub fn with_location(
        mut self,
        file: Option<impl Into<String>>,
        span: Option<radix_diagnostics::Span>,
    ) -> Self {
        self.file = file.map(Into::into);
        self.span = span;
        self
    }
}

/// Check `program_requires ⊆ emitter_features` before dispatching to an emitter plugin.
///
/// Missing tags are deduplicated and sorted in raw ASCII/UTF-8 byte order so the resulting
/// `E1979` diagnostic reports every unsupported feature in one pre-dispatch check.
#[must_use]
pub fn check_required_features(
    target: &str,
    tier: &str,
    family: &str,
    version: u32,
    program_requires: &[RequiredFeature],
    emitter_features: &[String],
) -> Result<(), radix_diagnostics::Diagnostic> {
    let mut missing: std::collections::BTreeMap<&str, &RequiredFeature> =
        std::collections::BTreeMap::new();
    for req in program_requires {
        if emitter_features.iter().any(|feat| feat == &req.tag) {
            continue;
        }
        missing
            .entry(req.tag.as_str())
            .and_modify(|existing| {
                let existing_located = existing.file.is_some() || existing.span.is_some();
                let current_located = req.file.is_some() || req.span.is_some();
                if !existing_located && current_located {
                    *existing = req;
                }
            })
            .or_insert(req);
    }
    if missing.is_empty() {
        return Ok(());
    }
    let missing_tags = missing.keys().copied().collect::<Vec<_>>().join(",");
    let message = format!(
        "plugin `{target}` does not support required {tier} feature(s) for {family} {version}: {missing_tags}"
    );
    let mut diagnostic = radix_diagnostics::Diagnostic::from_id(
        radix_diagnostics::DiagnosticId::EmitterMissingFeatures,
        message,
    )
    .with_arg("target", target)
    .with_arg("tier", tier)
    .with_arg("family", family)
    .with_arg("version", version.to_string())
    .with_arg("missing", missing_tags);
    if let Some(first_located) = missing
        .values()
        .find(|req| req.file.is_some() || req.span.is_some())
    {
        if let Some(file) = &first_located.file {
            diagnostic = diagnostic.with_file(file);
        }
        if let Some(span) = first_located.span {
            diagnostic = diagnostic.with_span(span);
        }
    }
    let provenance = missing
        .iter()
        .filter_map(|(tag, req)| {
            let file = req.file.as_deref()?;
            let location = match req.span {
                Some(span) => format!("{file}:{}:{}", span.start, span.end),
                None => file.to_owned(),
            };
            Some(format!("{tag}@{location}"))
        })
        .collect::<Vec<_>>();
    if !provenance.is_empty() {
        diagnostic = diagnostic.with_arg("provenance", provenance.join(","));
    }
    Err(diagnostic)
}

/// Preserve the diagnostic identity and named facts across string-only host APIs.
#[must_use]
pub fn schema_diagnostic_text(diagnostic: &radix_diagnostics::Diagnostic) -> String {
    let args = diagnostic
        .args
        .iter()
        .map(|arg| format!("{}={}", arg.name, arg.value))
        .collect::<Vec<_>>()
        .join(" ");
    format!(
        "error[{}] {args}: {}",
        diagnostic.code.unwrap_or("unknown"),
        diagnostic.message
    )
}

/// Format a route-schema mismatch error for an external emitter plugin.
///
/// Older `rust` plugins advertising an earlier HIR schema receive actionable upgrade guidance
/// naming the required HIR schema version and `faber library update faber-emit-rust`.
#[must_use]
pub fn schema_mismatch_error(
    target: &str,
    tier: &str,
    plugin_schema: u32,
    expected_schema: u32,
    package: bool,
) -> String {
    let route = if package { "package" } else { "single-input" };
    let mismatch = format!(
        "plugin expects {tier} schema version {plugin_schema}, this faber emits {expected_schema} on the {route} route"
    );
    if target == "rust" && tier == "hir" && plugin_schema < expected_schema {
        return format!(
            "{mismatch}; upgrade `faber-emit-rust` to a version compatible with HIR schema {expected_schema} (for managed installations, try `faber library update faber-emit-rust`)"
        );
    }
    mismatch
}

#[cfg(test)]
#[path = "emitter_operation_test.rs"]
mod tests;
