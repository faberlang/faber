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
    let route = if package { "package" } else { "single-input" };
    Err(radix_diagnostics::Diagnostic::from_id(
        radix_diagnostics::DiagnosticId::EmitterSchemaMismatch,
        schema_mismatch_error(target, tier, plugin_schema, expected_schema, package),
    )
    .with_arg("target", target)
    .with_arg("tier", tier)
    .with_arg("plugin_schema", plugin_schema.to_string())
    .with_arg("host_schema", expected_schema.to_string())
    .with_arg("route", route))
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
