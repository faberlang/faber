//! HIR transformation pass discovery and contract inventory for `faber passes`.
//!
//! Combines the shared pass discovery precedence (`discover_all_passes` /
//! `discover_all_passes_in` plus registered in-process passes) with the bounded
//! `capabilities` prober (`faber_ir_driver::pass_plan::probe_pass_capabilities_with_limits`)
//! and strict host HIR validation (`PassCapabilities::validate_with_host`).
//!
//! `faber passes` executes only explicit bounded `capabilities` probes on selected
//! pass providers and **never** invokes `transform`. A single highest-precedence
//! provider is retained per exact pass name (matching `discover_pass` /
//! `discover_pass_in`); failing or incompatible providers remain visible with
//! `available=no` (`"available": false` in `--json`) and an actionable refusal
//! reason rather than falling through to lower-precedence directories or aborting
//! the inventory.
//!
//! Subprocess stdout and stderr are captured internally with bounded limits so
//! malformed, crashing, refusing, or non-UTF-8 plugins never leak into parent
//! stdout/stderr or corrupt `faber passes --json`.

use std::collections::BTreeSet;
use std::path::PathBuf;

use clap::Args;
use faber_cli::emitter_protocol::{
    Discovered, HostHirIdentity, PassCapabilities, PassHirContract, PassProviderIdentity,
    discover_all_passes, discover_all_passes_in, in_process_pass,
};
use faber_ir_driver::pass_plan::{ProbeLimits, probe_pass_capabilities_with_limits};
use serde::Serialize;

/// JSON report schema version for `faber passes --json`.
pub(crate) const PASSES_JSON_SCHEMA_VERSION: u32 = 1;

/// Command-line flags for `faber passes`.
#[derive(Args, Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PassesArgs {
    /// Emit machine-readable versioned JSON with host HIR identity and pass
    /// inventory rows (runs bounded `capabilities` probes; never invokes `transform`).
    #[arg(long)]
    pub json: bool,
}

/// Machine-readable `faber passes --json` payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct PassesReport {
    pub schema_version: u32,
    pub faber_version: String,
    pub host: HostHirJson,
    pub passes: Vec<PassRow>,
}

/// Host HIR identity reported by `faber passes --json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct HostHirJson {
    pub protocol_version: u32,
    pub hir_schema: u32,
    pub hir_shape_hash: String,
}

/// One HIR contract direction (`input` or `output`) inside a pass inventory row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct PassHirContractJson {
    pub tier: String,
    pub schema_version: u32,
    pub shape_hash: String,
}

/// One resolved HIR pass row inside `PassesReport`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct PassRow {
    pub name: String,
    pub provider: String,
    pub path: String,
    pub in_process: bool,
    pub available: bool,
    pub protocol_version: Option<u32>,
    pub description: Option<String>,
    pub supports_package: Option<bool>,
    pub deterministic: Option<bool>,
    pub cacheable: Option<bool>,
    pub input: Option<PassHirContractJson>,
    pub output: Option<PassHirContractJson>,
    pub refusal_reason: Option<String>,
}

fn contract_to_json(contract: PassHirContract) -> PassHirContractJson {
    PassHirContractJson {
        tier: contract.tier.spelling().to_owned(),
        schema_version: contract.schema_version,
        shape_hash: contract.shape_hash_decimal(),
    }
}

fn probe_discovered_pass(
    discovered: Discovered,
    allow_in_process: bool,
    host: HostHirIdentity,
    limits: ProbeLimits,
) -> PassRow {
    let in_process = allow_in_process && in_process_pass(&discovered.path).is_some();
    let identity = if in_process {
        PassProviderIdentity::in_process(discovered.name, discovered.path)
    } else {
        PassProviderIdentity::external(discovered.name, discovered.path)
    };
    let provider = if identity.in_process {
        "in-process".to_owned()
    } else {
        "external".to_owned()
    };
    let path = identity.path.display().to_string();

    match probe_pass_capabilities_with_limits(&identity, limits) {
        Ok(caps) => row_from_capabilities(identity.name, provider, path, in_process, caps, host),
        Err(err) => PassRow {
            name: identity.name,
            provider,
            path,
            in_process,
            available: false,
            protocol_version: None,
            description: None,
            supports_package: None,
            deterministic: None,
            cacheable: None,
            input: None,
            output: None,
            refusal_reason: Some(err.reason),
        },
    }
}

fn row_from_capabilities(
    name: String,
    provider: String,
    path: String,
    in_process: bool,
    caps: PassCapabilities,
    host: HostHirIdentity,
) -> PassRow {
    let refusal_reason = match caps.validate_with_host(&name, host) {
        Ok(()) => None,
        Err(mismatch) => Some(mismatch.message),
    };
    let description = (!caps.description.is_empty()).then_some(caps.description);
    PassRow {
        name,
        provider,
        path,
        in_process,
        available: refusal_reason.is_none(),
        protocol_version: Some(caps.protocol_version),
        description,
        supports_package: Some(caps.supports_package),
        deterministic: Some(caps.deterministic),
        cacheable: Some(caps.cacheable),
        input: Some(contract_to_json(caps.input)),
        output: Some(contract_to_json(caps.output)),
        refusal_reason,
    }
}

/// Build the pass inventory report from an explicit list of discovered providers,
/// retaining a single highest-precedence provider per pass name and sorting rows
/// alphabetically by `name`.
pub(crate) fn collect_passes_report_from(
    discovered: Vec<Discovered>,
    allow_in_process: bool,
    host: HostHirIdentity,
    limits: ProbeLimits,
) -> PassesReport {
    let mut seen = BTreeSet::new();
    let mut selected: Vec<Discovered> = discovered
        .into_iter()
        .filter(|entry| seen.insert(entry.name.clone()))
        .collect();
    selected.sort_by(|left, right| left.name.cmp(&right.name));

    let passes = selected
        .into_iter()
        .map(|entry| probe_discovered_pass(entry, allow_in_process, host, limits))
        .collect();

    PassesReport {
        schema_version: PASSES_JSON_SCHEMA_VERSION,
        faber_version: env!("CARGO_PKG_VERSION").to_owned(),
        host: HostHirJson {
            protocol_version: host.protocol_version,
            hir_schema: host.schema_version,
            hir_shape_hash: host.shape_hash_decimal(),
        },
        passes,
    }
}

/// Discover and probe all ambient HIR passes (linked in-process passes and external
/// `faber-pass-*` executables). Never invokes `transform`.
pub(crate) fn collect_passes_report() -> PassesReport {
    collect_passes_report_from(
        discover_all_passes(),
        true,
        HostHirIdentity::current(),
        ProbeLimits::default(),
    )
}

/// Discover and probe `faber-pass-*` executables in explicit isolated search directories.
/// Never invokes `transform`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn collect_passes_report_in(
    dirs: &[PathBuf],
    host: HostHirIdentity,
    limits: ProbeLimits,
) -> PassesReport {
    collect_passes_report_from(discover_all_passes_in(dirs), false, host, limits)
}

/// Serialize a [`PassesReport`] into compact single-line JSON.
///
/// # Errors
///
/// Returns a descriptive string if JSON serialization fails.
pub(crate) fn render_passes_json(report: &PassesReport) -> Result<String, String> {
    serde_json::to_string(report)
        .map_err(|err| format!("cannot serialize passes JSON report: {err}"))
}

/// Render a [`PassesReport`] as a human-readable line-per-pass inventory table.
pub(crate) fn render_passes_table(report: &PassesReport) -> String {
    if report.passes.is_empty() {
        return format!(
            "no HIR passes discovered (protocol={}, hir_schema={}, hir_shape_hash={})",
            report.host.protocol_version, report.host.hir_schema, report.host.hir_shape_hash
        );
    }

    report
        .passes
        .iter()
        .map(render_pass_row)
        .collect::<Vec<_>>()
        .join("\n")
}

fn render_pass_row(row: &PassRow) -> String {
    let mut parts = vec![
        row.name.clone(),
        format!("available={}", yes_no(row.available)),
        format!("provider={}", row.provider),
    ];
    if let Some(protocol_version) = row.protocol_version {
        parts.push(format!("protocol={protocol_version}"));
    }
    if let Some(supports_package) = row.supports_package {
        parts.push(format!("package={}", yes_no(supports_package)));
    }
    if let Some(deterministic) = row.deterministic {
        parts.push(format!("deterministic={}", yes_no(deterministic)));
    }
    if let Some(cacheable) = row.cacheable {
        parts.push(format!("cacheable={}", yes_no(cacheable)));
    }
    if let Some(input) = &row.input {
        parts.push(format!(
            "input={}:{}:{}",
            input.tier, input.schema_version, input.shape_hash
        ));
    }
    if let Some(output) = &row.output {
        parts.push(format!(
            "output={}:{}:{}",
            output.tier, output.schema_version, output.shape_hash
        ));
    }
    parts.push(format!("path={}", sanitize_single_line(&row.path)));
    if let Some(reason) = &row.refusal_reason {
        parts.push(format!("reason={}", sanitize_single_line(reason)));
    } else if let Some(description) = &row.description {
        parts.push(format!("note={}", sanitize_single_line(description)));
    }
    parts.join(" ")
}

fn sanitize_single_line(value: &str) -> String {
    value
        .chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect::<String>()
        .trim()
        .to_owned()
}

fn yes_no(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}

/// Print the HIR pass inventory (or `--json` report) to stdout, adding one final newline.
///
/// # Panics
///
/// Standard print macros can panic if their output stream cannot be written.
pub(crate) fn cmd_passes(args: &PassesArgs) {
    let report = collect_passes_report();
    if args.json {
        match render_passes_json(&report) {
            Ok(output) => println!("{output}"),
            Err(message) => {
                eprintln!("error: {message}");
                faber_cli::exit_status::exit_software();
            }
        }
    } else {
        println!("{}", render_passes_table(&report));
    }
}

#[cfg(test)]
#[path = "passes_test.rs"]
mod tests;
