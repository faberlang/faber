//! Product policy and rendering for `faber cost`, a static report over validated MIR.
//!
//! Package discovery, reader configuration, semantic analysis, linking, and MIR lowering belong
//! to the package APIs. This module borrows the resulting `ValidatedMir` and matching interner
//! inside `with_lowered_package_mir`, then copies classified sites and resolved function names
//! into an owned report. `radix_mir::cost_sites` and `cost_rollups` classify and count sites;
//! this layer owns the threshold, deterministic presentation order, and text/JSON output. It
//! neither emits target code nor executes the program. Cost units are relative classes, not time.
//!
//! Version 1 has no definition-to-file map. Site identity is the lowered program's function ID,
//! optional source `DefId`, block ID, and byte span, not a persistent or path-bearing identity.
//! Display context comes from a best-effort read of the raw package entry source whenever both
//! span endpoints fit that buffer. The site's actual file provenance and frontmatter alignment
//! are not verified by that bounds check. Source lines are UTF-8-capped and interned per line
//! offset so repeated sites cannot multiply retained copies of a long line.
//!
//! Filtering precedes every roll-up, so totals describe visible sites only. Numeric sites sort
//! by descending class, then uncosted and foldable sites; functions without visible sites vanish.
//! Package/configuration/lowering failures return diagnostics; optional source-context reads fail
//! silently. The CLI prints to stdout, reports failures to stderr, and exits with a classified
//! status. Without the `runner` feature it reports unavailability rather than attempting analysis.
//! Source and support-file reads, and any embedded support-cache materialization, belong to the
//! package path; this module writes no report files and launches no external tools.
//!
//! JSON version 1 uses `CostReport` and its nested records below; absent optional fields serialize
//! as `null`, not omitted keys. The classification contract is in
//! `crates/radix-mir/src/cost_analysis.rs`; package orchestration is reached through
//! `faber_cli::package::with_lowered_package_mir`.

use crate::cli::CostArgs;
use faber_cli::package;
use radix::module::codegen::Target;
use radix::module::diagnostics::Diagnostic;
use radix_mir::{
    CostClass, CostFamily, CostFunctionRollup, CostSite, CostSiteKind, CostTag, IntegerOperation,
    IntegerOperationSite, IntegerPrecision, IntegerWidth, MirBinOp, MirUnOp, cost_rollups,
    cost_sites, integer_operation_sites,
};
use serde::Serialize;
use serde::ser::Serializer;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;

/// Legend line present in both human and JSON output.
pub(crate) const COST_LEGEND: &str = "cost units are relative classes, not time";

/// Version of the `--json` machine contract.
pub(crate) const COST_REPORT_VERSION: u32 = 1;

/// Maximum retained bytes of a site `source_line`. Truncated at a UTF-8
/// boundary; sites on the same physical line share one allocation.
pub(crate) const SOURCE_LINE_CAP: usize = 256;

/// Versioned cost report shared by the human renderer and `--json`.
///
/// `build_report` constructs coherent counts and ordering; these public fields do not enforce
/// those relationships on manually constructed values. Empty site/function lists are valid and
/// mean no reportable sites remain, not that package lowering failed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct CostReport {
    /// Schema revision; constructed with `COST_REPORT_VERSION`.
    pub version: u32,
    /// Interpretation warning shared with human output.
    pub legend: String,
    /// Requested numeric threshold as `C` followed by its base-ten exponent.
    pub min_class: String,
    /// Aggregate over the filtered sites, not every operation in the program.
    pub package: CostPackageJson,
    /// Roll-ups for functions with visible sites, sorted by dominant class, name, then ID.
    pub functions: Vec<CostFunctionJson>,
    /// Visible sites in report order; empty means no sites survived selection.
    pub sites: Vec<CostSiteJson>,
    /// Integer operations are reported separately from conversion costs and thresholds.
    /// Omitted when empty to retain the conversion-only JSON shape.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub arithmetic: Vec<IntegerOperationJson>,
}

/// Semantic widths and possible native CLIF routes for one integer operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct IntegerOperationJson {
    pub function: u32,
    pub name: Option<String>,
    pub block: u32,
    pub span: CostSpanJson,
    pub operation: &'static str,
    pub operands: [Option<String>; 2],
    pub result: String,
    pub precision: &'static str,
    pub native_route: &'static str,
    pub hot: bool,
}

/// Package-level roll-up.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct CostPackageJson {
    /// Display spelling of the input path; not necessarily a canonical filesystem path.
    pub input: String,
    /// Greatest visible numeric class, or `None` if only F/U sites or no sites remain.
    pub dominant: Option<String>,
    /// Nonempty numeric buckets in descending class order; F/U are counted separately.
    pub histogram: Vec<CostHistogramBin>,
    /// Number of visible sites tagged F (foldable), not a count of eliminated instructions.
    pub foldable: usize,
    /// Number of visible sites tagged U (no numeric cost classification).
    pub uncosted: usize,
    /// Visible sites in loop-member blocks; overlaps the numeric, F, and U counts.
    pub hot: usize,
    /// Total visible sites, including F and U.
    pub sites: usize,
}

/// Per-function roll-up.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct CostFunctionJson {
    /// MIR function ID within this lowered program, not a vector index or persistent identity.
    pub id: u32,
    /// Name resolved with the lowering interner, or `None` for unnamed/unmapped functions.
    pub name: Option<String>,
    /// Source definition ID from the first visible site, scoped to this lowered program.
    /// `None` means that site has no source definition; MIR IDs are not portable source IDs.
    pub source: Option<u32>,
    /// Greatest visible numeric class, or `None` when this function has only F/U sites.
    pub dominant: Option<String>,
    /// Numeric class counts in descending order, excluding F/U sites.
    pub histogram: Vec<CostHistogramBin>,
    /// Number of visible F sites in this function.
    pub foldable: usize,
    /// Number of visible U sites in this function.
    pub uncosted: usize,
    /// Number of visible sites in loop-member blocks, regardless of tag.
    pub hot: usize,
}

/// One histogram bucket (`C3×1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct CostHistogramBin {
    /// Numeric class spelling, such as `C3`.
    pub class: String,
    /// Number of visible sites in this class; not an execution frequency.
    pub count: usize,
}

/// One classified site.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct CostSiteJson {
    /// Owning MIR function ID in the lowered program.
    pub function: u32,
    /// Resolved function label, or `None` when the name map has no entry.
    pub name: Option<String>,
    /// Optional source definition ID of the owning function; not a file ID.
    pub source: Option<u32>,
    /// MIR block ID scoped to the owning function.
    pub block: u32,
    /// Statement or terminator byte range; carries no file identity.
    pub span: CostSpanJson,
    /// Origin label: `convert` or `extern-call`.
    pub kind: String,
    /// Stable report spelling of the classified conversion family or `unknown-extern`.
    pub family: String,
    /// Numeric class (`C` plus exponent), F for foldable, or U for uncosted.
    /// Size amplification can produce numeric classes beyond the CLI's C0..C3 threshold choices.
    pub tag: String,
    /// Whether the classifier placed this site in a loop-member block; not profile data.
    pub hot: bool,
    /// Static shape/capacity element count used by classification, or `None` if unavailable.
    pub element_count: Option<u64>,
    /// Raw entry-file display path when both span endpoints fit its buffer; not verified origin.
    pub file: Option<String>,
    /// UTF-8 prefix of the entry-buffer line at span start, capped at `SOURCE_LINE_CAP` bytes.
    /// Sites with the same line offset share storage; `None` means no display context was attached.
    #[serde(serialize_with = "serialize_opt_arc_string")]
    pub source_line: Option<Arc<String>>,
}

/// Serialize shared line storage as an ordinary nullable JSON string, without exposing `Arc`.
fn serialize_opt_arc_string<S: Serializer>(
    value: &Option<Arc<String>>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match value.as_deref() {
        Some(line) => serializer.serialize_some(line.as_str()),
        None => serializer.serialize_none(),
    }
}

/// Statement span as a half-open byte range — not a path-bearing type.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct CostSpanJson {
    /// Inclusive source byte offset.
    pub start: u32,
    /// Exclusive source byte offset.
    pub end: u32,
}

/// Report the first path argument; reject stdin and invalid numeric thresholds before analysis.
///
/// Writes pretty JSON or human text to stdout. Configuration/lowering diagnostics determine the
/// failure status; JSON serialization failure exits with `SOFTWARE`. Extra inputs are not visited.
#[cfg(feature = "run")]
pub(super) fn cmd_cost(args: &CostArgs) {
    if args.input.is_empty() || args.input[0] == "-" {
        eprintln!("error: package cost requires a path input");
        faber_cli::exit_status::exit_usage();
    }
    let min_class = match parse_min_class(&args.min_class) {
        Ok(class) => class,
        Err(message) => {
            eprintln!("error: {message}");
            faber_cli::exit_status::exit_usage();
        }
    };
    let input = package::absolutize_path(Path::new(&args.input[0]));
    match cost_report_for_input_with_policy(
        &input,
        args.source.locale.as_deref(),
        args.diagnostics.diagnostics_locale.as_deref(),
        args.diagnostics.diagnostic_policy(),
        min_class,
    ) {
        Ok(report) => {
            if args.json {
                match serde_json::to_string_pretty(&report) {
                    Ok(json) => println!("{json}"),
                    Err(err) => {
                        eprintln!("error: failed to render cost JSON: {err}");
                        faber_cli::exit_status::exit_software();
                    }
                }
            } else {
                print!("{}", render_human(&report));
            }
        }
        Err((diagnostics, locale_pack)) => {
            faber_cli::postprocess::print_diagnostics(
                &diagnostics,
                args.diagnostics.diagnostic_mode(),
                locale_pack.as_ref(),
            );
            faber_cli::exit_status::exit_for_diagnostics(&diagnostics);
        }
    }
}

/// Refuse cost reporting with `UNAVAILABLE` when package MIR support is not compiled in.
#[cfg(not(feature = "run"))]
pub(super) fn cmd_cost(_args: &CostArgs) {
    super::exit_runner_feature_unavailable("cost");
}

/// Lower a path-shaped package input and copy a self-contained report out of its MIR callback.
///
/// Relative inputs are made absolute. `locale` selects the reader override; `diagnostics_locale`
/// selects message rendering independently. `None` delegates either choice to package policy.
/// Uses `HirRust` as the configuration target, but requests MIR rather than source emission or
/// backend-availability proof. Local imports are linked; external library calls remain
/// provider-backed instead of incorporating library bodies. CLI planning receives no runtime
/// arguments, so required operands can reject the request even though no entry is executed.
/// A failed optional entry-source read only removes display context, not classified sites.
///
/// # Errors
///
/// Returns diagnostics for package/locale discovery, analysis, qualification, CLI planning,
/// linking, specialization, device configuration, or MIR lowering/validation. Reads package
/// sources and may evaluate compile-time expressions, but does not print or execute the entry.
#[cfg(feature = "run")]
#[allow(dead_code)]
pub(crate) fn cost_report_for_input(
    input: &Path,
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    min_class: CostClass,
) -> Result<CostReport, Vec<Diagnostic>> {
    cost_report_for_input_with_policy(
        input,
        locale,
        diagnostics_locale,
        radix::module::driver::DiagnosticPolicy::default(),
        min_class,
    )
    .map_err(|(diagnostics, _)| diagnostics)
}

#[cfg(feature = "run")]
fn cost_report_for_input_with_policy(
    input: &Path,
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    diagnostic_policy: radix::module::driver::DiagnosticPolicy,
    min_class: CostClass,
) -> Result<CostReport, (Vec<Diagnostic>, Option<radix::module::locale::LocalePack>)> {
    let input_path = package::absolutize_path(input);
    let (config, locale_pack) =
        match package::config_with_locale(Target::HirRust, &input_path, locale, diagnostics_locale)
        {
            Ok(pair) => pair,
            Err(diag) => {
                let diag = package::attach_path_diagnostic_context(diag);
                return Err((vec![*diag], None));
            }
        };
    let effective_policy = match package::resolve_diagnostic_policy(&diagnostic_policy, &input_path)
    {
        Ok(policy) => policy,
        Err(diag) => return Err((vec![*diag], locale_pack)),
    };
    let config = config.with_diagnostic_policy(effective_policy);
    // The callback's interner and MIR share an identity scope. Resolve names while both are
    // borrowed, so the returned report needs neither the lowering arenas nor a live proof token.
    let (sites, arithmetic, names) =
        package::with_lowered_package_mir(&config, &input_path, |lowered| {
            let sites = cost_sites(&lowered.validated);
            let arithmetic = integer_operation_sites(&lowered.validated);
            let mut names = BTreeMap::new();
            for function in &lowered.validated.program().functions {
                if let Some(sym) = function.name {
                    names.insert(function.id.0, lowered.interner.resolve(sym).to_owned());
                }
            }
            (sites, arithmetic, names)
        })
        .map_err(|diagnostics| (diagnostics, locale_pack))?;
    let (entry_file, entry_source) = entry_source_context(&input_path);
    let mut report = build_report(
        &input_path,
        sites,
        &names,
        min_class,
        entry_file.as_deref(),
        entry_source.as_deref(),
    );
    report.arithmetic = arithmetic
        .iter()
        .map(|site| integer_json(site, &names))
        .collect();
    Ok(report)
}

/// Build an owned report from sites and names belonging to the same lowered program.
///
/// The numeric threshold never hides F/U sites. All counts are recomputed after filtering.
/// Sites sort by tag rank, hotness, function ID, and span; equal keys retain their input order.
/// Function roll-ups sort by descending dominant class, optional name, then ID. `names` may omit
/// synthetic functions. Missing either entry context argument suppresses both path and line.
/// This is a pure transformation; it performs no I/O or validation of source identities.
pub(crate) fn build_report(
    input: &Path,
    sites: Vec<CostSite>,
    names: &BTreeMap<u32, String>,
    min_class: CostClass,
    entry_file: Option<&str>,
    entry_source: Option<&str>,
) -> CostReport {
    // Roll up only visible sites: otherwise the summary could claim a dominant class or counts
    // that the report's site list does not contain. F/U survive the numeric threshold on purpose.
    let mut sites: Vec<_> = sites
        .into_iter()
        .filter(|site| site_visible(site, min_class))
        .collect();
    sort_sites(&mut sites);
    let rollups = cost_rollups(&sites);
    let mut functions: Vec<CostFunctionJson> = rollups
        .iter()
        .map(|rollup| function_json(rollup, &sites, names))
        .collect();
    functions.sort_by(|left, right| {
        class_rank_opt(right.dominant.as_deref())
            .cmp(&class_rank_opt(left.dominant.as_deref()))
            .then(left.name.cmp(&right.name))
            .then(left.id.cmp(&right.id))
    });
    let package = package_json(input, &rollups, sites.len());
    let mut intern = SourceLineInterner::new(entry_file, entry_source);
    let site_views = sites
        .iter()
        .map(|site| site_json(site, names, &mut intern))
        .collect();
    CostReport {
        version: COST_REPORT_VERSION,
        legend: COST_LEGEND.to_owned(),
        min_class: class_name(min_class),
        package,
        functions,
        sites: site_views,
        arithmetic: Vec::new(),
    }
}

/// Render the report's existing order as legend, sites, functions, and package roll-up.
///
/// Empty lists get explicit `(none)` markers. Control characters are removed from source-derived
/// labels and paths on this text surface; JSON preserves them as escaped string contents.
/// Returns newline-terminated text without writing it.
pub(crate) fn render_human(report: &CostReport) -> String {
    let mut out = String::new();
    out.push_str(&report.legend);
    out.push('\n');
    out.push('\n');
    out.push_str("sites:\n");
    if report.sites.is_empty() {
        out.push_str("  (none)\n");
    } else {
        for site in &report.sites {
            out.push_str("  ");
            out.push_str(&render_site_line(site));
            out.push('\n');
        }
    }
    if !report.arithmetic.is_empty() {
        out.push_str("\narithmetic (native CLIF candidates):\n");
        for site in &report.arithmetic {
            let operands = site
                .operands
                .iter()
                .flatten()
                .cloned()
                .collect::<Vec<_>>()
                .join(", ");
            let name = site
                .name
                .as_deref()
                .map(strip_controls)
                .unwrap_or_else(|| format!("fn={}", site.function));
            let hot = if site.hot { " hot" } else { "" };
            out.push_str(&format!(
                "  {name}{hot} {} ({operands}) -> {} precision={} route={} span={}..{}\n",
                site.operation,
                site.result,
                site.precision,
                site.native_route,
                site.span.start,
                site.span.end
            ));
        }
    }
    out.push('\n');
    out.push_str("functions:\n");
    if report.functions.is_empty() {
        out.push_str("  (none)\n");
    } else {
        for function in &report.functions {
            let label = function
                .name
                .as_deref()
                .map(strip_controls)
                .unwrap_or_else(|| format!("fn={}", function.id));
            let body = render_rollup_body(
                function.dominant.as_deref(),
                &function.histogram,
                function.foldable,
                function.uncosted,
                function.hot,
            );
            out.push_str(&format!("  {label}: {body}\n"));
        }
    }
    out.push('\n');
    let body = render_rollup_body(
        report.package.dominant.as_deref(),
        &report.package.histogram,
        report.package.foldable,
        report.package.uncosted,
        report.package.hot,
    );
    out.push_str(&format!("package: {body}\n"));
    out
}

/// Serialize compact JSON for contract tests; unlike the CLI, adds no whitespace or final newline.
///
/// # Errors
///
/// Propagates `serde_json` serialization failures.
#[cfg(test)]
pub(crate) fn render_json_compact(report: &CostReport) -> Result<String, serde_json::Error> {
    serde_json::to_string(report)
}

/// Accept trimmed `C0` through `C3`, their lowercase forms, or bare digits 0 through 3.
///
/// # Errors
///
/// Returns a usage message for any other spelling, including the nonnumeric F/U tags.
pub(crate) fn parse_min_class(raw: &str) -> Result<CostClass, String> {
    let normalized = raw.trim();
    let log10 = match normalized {
        "C0" | "c0" | "0" => 0,
        "C1" | "c1" | "1" => 1,
        "C2" | "c2" | "2" => 2,
        "C3" | "c3" | "3" => 3,
        _ => {
            return Err(format!(
                "unknown cost class '{raw}'; expected C0, C1, C2, or C3"
            ));
        }
    };
    Ok(CostClass::from_log10(log10))
}

/// Keep nonnumeric side buckets even when a caller asks to hide cheap numeric sites.
fn site_visible(site: &CostSite, min_class: CostClass) -> bool {
    match site.tag {
        CostTag::Class(class) => class.log10() >= min_class.log10(),
        CostTag::F | CostTag::U => true,
    }
}

/// Sort numeric tags by descending exponent, then U, then F; prefer hot sites within each tag.
/// Function ID and ascending span endpoints break ties deterministically; exact ties stay stable.
fn sort_sites(sites: &mut [CostSite]) {
    sites.sort_by(|left, right| {
        tag_rank(right.tag)
            .cmp(&tag_rank(left.tag))
            .then(right.hot.cmp(&left.hot))
            .then(left.function.0.cmp(&right.function.0))
            .then(left.span.start.cmp(&right.span.start))
            .then(left.span.end.cmp(&right.span.end))
    });
}

/// Order numeric classes above U and F without treating either side bucket as a numeric cost.
fn tag_rank(tag: CostTag) -> u16 {
    match tag {
        CostTag::Class(class) => 2 + u16::from(class.log10()),
        CostTag::U => 1,
        CostTag::F => 0,
    }
}

/// Rank a rendered dominant class; missing or unparsable labels sort below numeric classes.
fn class_rank_opt(tag: Option<&str>) -> u16 {
    tag.and_then(|name| name.strip_prefix('C'))
        .and_then(|digits| digits.parse::<u8>().ok())
        .map(|log10| 2 + u16::from(log10))
        .unwrap_or(0)
}

/// Resolve a roll-up's name and take its optional source definition from the first matching site.
fn function_json(
    rollup: &CostFunctionRollup,
    sites: &[CostSite],
    names: &BTreeMap<u32, String>,
) -> CostFunctionJson {
    let sample = sites.iter().find(|site| site.function == rollup.function);
    CostFunctionJson {
        id: rollup.function.0,
        name: names.get(&rollup.function.0).cloned(),
        source: sample.and_then(|site| site.source).map(|id| id.0),
        dominant: rollup.dominant.map(class_name),
        histogram: histogram_json(&rollup.class_histogram),
        foldable: rollup.foldable,
        uncosted: rollup.uncosted,
        hot: rollup.hot,
    }
}

/// Sum already-filtered function buckets and choose the greatest numeric class across them.
fn package_json(
    input: &Path,
    rollups: &[CostFunctionRollup],
    site_count: usize,
) -> CostPackageJson {
    let mut counts: BTreeMap<u8, usize> = BTreeMap::new();
    let mut foldable = 0;
    let mut uncosted = 0;
    let mut hot = 0;
    let mut dominant = None;
    for rollup in rollups {
        foldable += rollup.foldable;
        uncosted += rollup.uncosted;
        hot += rollup.hot;
        if let Some(class) = rollup.dominant {
            dominant = Some(dominant.map_or(class, |best: CostClass| best.max(class)));
        }
        for (class, count) in &rollup.class_histogram {
            *counts.entry(class.log10()).or_insert(0) += *count;
        }
    }
    let histogram: Vec<(CostClass, usize)> = counts
        .into_iter()
        .map(|(log10, count)| (CostClass::from_log10(log10), count))
        .collect();
    CostPackageJson {
        input: input.display().to_string(),
        dominant: dominant.map(class_name),
        histogram: histogram_json(&histogram),
        foldable,
        uncosted,
        hot,
        sites: site_count,
    }
}

/// Reverse the analysis layer's ascending buckets for descending report presentation.
fn histogram_json(histogram: &[(CostClass, usize)]) -> Vec<CostHistogramBin> {
    histogram
        .iter()
        .rev()
        .map(|(class, count)| CostHistogramBin {
            class: class_name(*class),
            count: *count,
        })
        .collect()
}

/// Copy arena-independent site facts and attach only the optional entry-buffer display context.
fn site_json(
    site: &CostSite,
    names: &BTreeMap<u32, String>,
    intern: &mut SourceLineInterner<'_>,
) -> CostSiteJson {
    let (file, source_line) = intern.context(site);
    CostSiteJson {
        function: site.function.0,
        name: names.get(&site.function.0).cloned(),
        source: site.source.map(|id| id.0),
        block: site.block.0,
        span: CostSpanJson {
            start: site.span.start,
            end: site.span.end,
        },
        kind: kind_name(site.kind).to_owned(),
        family: family_name(site.family).to_owned(),
        tag: tag_name(site.tag),
        hot: site.hot,
        element_count: site.element_count,
        file,
        source_line,
    }
}

fn integer_width_name(width: IntegerWidth) -> String {
    match width {
        IntegerWidth::Fixed(bits) => format!("{bits} bits"),
        IntegerWidth::Unbounded => "inf".to_owned(),
        IntegerWidth::Unknown => "unknown".to_owned(),
    }
}

fn integer_operation_name(operation: IntegerOperation) -> &'static str {
    match operation {
        IntegerOperation::Unary(MirUnOp::Neg) => "neg",
        IntegerOperation::Unary(MirUnOp::BitNot) => "bit-not",
        IntegerOperation::Unary(_) => "unknown",
        IntegerOperation::Binary(op) => match op {
            MirBinOp::Add => "add",
            MirBinOp::Sub => "sub",
            MirBinOp::Mul => "mul",
            MirBinOp::Div => "div",
            MirBinOp::Mod => "mod",
            MirBinOp::DivWord(_) => "div-word",
            MirBinOp::ModWord(_) => "mod-word",
            MirBinOp::BitAnd => "bit-and",
            MirBinOp::BitOr => "bit-or",
            MirBinOp::BitXor => "bit-xor",
            MirBinOp::Shl => "shl",
            MirBinOp::Shr => "shr",
            _ => "unknown",
        },
    }
}

/// Describe possible CLIF routes, using semantic widths as evidence. The backend also
/// considers carrier proofs, operation-specific lowering and store fusion. These labels
/// cannot establish which instructions survive optimization.
fn native_integer_route(site: &IntegerOperationSite) -> &'static str {
    let widths = || site.operands.iter().flatten().copied().chain([site.result]);
    if widths().any(|width| width == IntegerWidth::Unbounded) {
        return "runtime-helper";
    }
    if widths().any(|width| width == IntegerWidth::Unknown) {
        return "unknown";
    }
    if widths().any(|width| matches!(width, IntegerWidth::Fixed(bits) if bits > 64)) {
        // Fixed wide integer values have a wide-limb representation in CLIF. Some
        // lowering and fusion paths can bypass the general runtime helper.
        return "fixed-multiword/runtime-helper (conditional)";
    }
    if widths().any(|width| matches!(width, IntegerWidth::Fixed(64))) {
        // Exact intermediates can use a two-word carrier even when the final
        // destination is a scalar. Carrier proofs and store fusion affect this.
        return "scalar/fixed-multiword (conditional)";
    }
    "scalar (conditional)"
}

fn integer_json(
    site: &IntegerOperationSite,
    names: &BTreeMap<u32, String>,
) -> IntegerOperationJson {
    IntegerOperationJson {
        function: site.function.0,
        name: names.get(&site.function.0).cloned(),
        block: site.block.0,
        span: CostSpanJson {
            start: site.span.start,
            end: site.span.end,
        },
        operation: integer_operation_name(site.operation),
        operands: site.operands.map(|width| width.map(integer_width_name)),
        result: integer_width_name(site.result),
        precision: match site.precision {
            IntegerPrecision::Static => "static",
            IntegerPrecision::Unbounded => "unbounded",
            IntegerPrecision::Unknown => "unknown",
        },
        native_route: native_integer_route(site),
        hot: site.hot,
    }
}

/// Cache lines by their start byte offset in one entry buffer, not by line text.
///
/// The cached ranges include the terminating newline's byte position for lookup, but the stored
/// text excludes it. Each retained string is capped before allocation; repeated sites on a long
/// line cannot multiply its retained text. Offsets refer only to the borrowed entry buffer, not a
/// package-wide source map.
struct SourceLineInterner<'a> {
    /// Entry display path; context is suppressed unless `source` is also present.
    file: Option<&'a str>,
    /// Raw entry buffer; `None` suppresses line/path context without dropping any cost sites.
    source: Option<&'a str>,
    /// Shared, capped line prefixes keyed by byte offset, not by text content.
    by_start: HashMap<usize, Arc<String>>,
    /// Discovered line intervals, including the newline position or the final end-of-buffer.
    ranges: Vec<(usize, usize)>,
}

impl<'a> SourceLineInterner<'a> {
    /// Start without scanning the source; ranges and capped strings are discovered on demand.
    fn new(file: Option<&'a str>, source: Option<&'a str>) -> Self {
        Self {
            file,
            source,
            by_start: HashMap::new(),
            ranges: Vec::new(),
        }
    }

    /// Attach entry context only when both endpoints fit; this does not establish file provenance.
    /// Neither frontmatter offsets nor imported-file identity are translated into this buffer.
    fn context(&mut self, site: &CostSite) -> (Option<String>, Option<Arc<String>>) {
        let (Some(file), Some(source)) = (self.file, self.source) else {
            return (None, None);
        };
        let start = site.span.start as usize;
        let end = site.span.end as usize;
        if start > source.len() || end > source.len() {
            return (None, None);
        }
        (Some(file.to_owned()), Some(self.intern_line(source, start)))
    }

    /// Reuse a cached physical line, or compute its bounds and retain only its capped prefix.
    fn intern_line(&mut self, source: &str, offset: usize) -> Arc<String> {
        for &(start, end) in &self.ranges {
            if offset >= start
                && offset <= end
                && let Some(text) = self.by_start.get(&start)
            {
                return text.clone();
            }
        }
        let (start, end) = line_bounds(source, offset);
        let interned = Arc::new(capped_source_line(&source[start..end]).to_owned());
        self.by_start.insert(start, interned.clone());
        self.ranges.push((start, end));
        interned
    }
}

/// Find the line excluding its newline; clamp the offset and snap backward to a UTF-8 boundary.
fn line_bounds(source: &str, offset: usize) -> (usize, usize) {
    let offset = snap_char_boundary(source, offset.min(source.len()));
    let start = source[..offset].rfind('\n').map_or(0, |i| i + 1);
    let end = source[offset..]
        .find('\n')
        .map_or(source.len(), |i| offset + i);
    (start, end)
}

/// Snap an in-bounds byte offset backward so subsequent string slicing cannot split a character.
fn snap_char_boundary(source: &str, mut offset: usize) -> usize {
    while offset > 0 && !source.is_char_boundary(offset) {
        offset -= 1;
    }
    offset
}

/// Bound retained bytes without creating invalid UTF-8; truncation adds no ellipsis.
fn capped_source_line(line: &str) -> &str {
    if line.len() <= SOURCE_LINE_CAP {
        return line;
    }
    let mut end = SOURCE_LINE_CAP;
    while end > 0 && !line.is_char_boundary(end) {
        end -= 1;
    }
    &line[..end]
}

/// Keep terminal control characters out of human-readable source labels and paths.
fn strip_controls(input: &str) -> String {
    input.chars().filter(|ch| !ch.is_control()).collect()
}

/// Best-effort raw entry-file context; discovery/read failures do not invalidate the cost report.
/// Frontmatter remains in this buffer, unlike the peeled source indexed by parser spans.
fn entry_source_context(input: &Path) -> (Option<String>, Option<String>) {
    let Ok(spec) = package::discover_package(input) else {
        return (None, None);
    };
    let file = spec.entry.display().to_string();
    match std::fs::read_to_string(&spec.entry) {
        Ok(source) => (Some(file), Some(source)),
        Err(_) => (None, None),
    }
}

/// Render identity and classification on one line; retained source text is JSON-only.
fn render_site_line(site: &CostSiteJson) -> String {
    let mut line = String::new();
    line.push_str(&site.tag);
    if site.hot {
        line.push_str(" hot");
    }
    line.push(' ');
    line.push_str(&site.kind);
    line.push(' ');
    line.push_str(&site.family);
    if let Some(name) = site.name.as_deref() {
        line.push(' ');
        line.push_str(&strip_controls(name));
    }
    line.push_str(&format!(" fn={}", site.function));
    if let Some(source) = site.source {
        line.push_str(&format!(" def={source}"));
    }
    line.push_str(&format!(" span={}..{}", site.span.start, site.span.end));
    if let Some(count) = site.element_count {
        line.push_str(&format!(" n={count}"));
    }
    if let Some(file) = site.file.as_deref() {
        line.push_str(&format!(" file={}", strip_controls(file)));
    }
    line
}

/// Omit zero side buckets and use `no sites` when no class or count can be displayed.
fn render_rollup_body(
    dominant: Option<&str>,
    histogram: &[CostHistogramBin],
    foldable: usize,
    uncosted: usize,
    hot: usize,
) -> String {
    let mut chunks = Vec::new();
    if let Some(class) = dominant {
        let hist = histogram
            .iter()
            .map(|bin| format!("{}×{}", bin.class, bin.count))
            .collect::<Vec<_>>()
            .join(", ");
        if hist.is_empty() {
            chunks.push(format!("dominant {class}"));
        } else {
            chunks.push(format!("dominant {class} · {hist}"));
        }
    }
    if foldable > 0 {
        chunks.push(format!("F×{foldable}"));
    }
    if uncosted > 0 {
        chunks.push(format!("U×{uncosted}"));
    }
    if hot > 0 {
        chunks.push(format!("hot×{hot}"));
    }
    if chunks.is_empty() {
        "no sites".to_owned()
    } else {
        chunks.join(" · ")
    }
}

/// Encode the class exponent rather than estimating elapsed time or instruction count.
fn class_name(class: CostClass) -> String {
    format!("C{}", class.log10())
}

/// Give numeric and side-bucket tags the same spelling on both report surfaces.
fn tag_name(tag: CostTag) -> String {
    match tag {
        CostTag::F => "F".to_owned(),
        CostTag::U => "U".to_owned(),
        CostTag::Class(class) => class_name(class),
    }
}

/// Translate the MIR origin enum to the versioned report's kebab-case labels.
fn kind_name(kind: CostSiteKind) -> &'static str {
    match kind {
        CostSiteKind::Convert => "convert",
        CostSiteKind::ExternCall => "extern-call",
    }
}

/// Keep serialized family labels independent of Rust enum/debug spellings.
fn family_name(family: CostFamily) -> &'static str {
    match family {
        CostFamily::Cast => "cast",
        CostFamily::BytesWindowUnpack => "octeti-window-unpack",
        CostFamily::StringToInt => "textus-to-numerus",
        CostFamily::IntToString => "numerus-to-textus",
        CostFamily::ClassRecordExtraction => "genus-record-extraction",
        CostFamily::ListTensor => "list-tensor",
        CostFamily::RegisterWindow => "register-window",
        CostFamily::RegisterBridge => "register-bridge",
        CostFamily::RegisterList => "register-lista",
        CostFamily::StringToRegex => "textus-to-regex",
        CostFamily::ValueJson => "valor-json",
        CostFamily::ConstantOperand => "constant-operand",
        CostFamily::UnknownExtern => "unknown-extern",
    }
}

/// Make a synthetic site with the supplied classification, block zero, and no static size.
///
/// Uses `function + 100` for a source definition and `start..start + 10` for its span.
///
/// # Panics
///
/// With overflow checks enabled, panics if either addition exceeds `u32`; test callers must keep
/// both inputs in range.
#[cfg(test)]
pub(crate) fn test_site(
    function: u32,
    start: u32,
    tag: CostTag,
    family: CostFamily,
    kind: CostSiteKind,
    hot: bool,
) -> CostSite {
    use radix::module::diagnostics::Span;
    use radix::module::mir::{MirBlockId, MirFunctionId};
    use radix_types::DefId;
    CostSite {
        function: MirFunctionId(function),
        source: Some(DefId(function + 100)),
        name: None,
        block: MirBlockId(0),
        span: Span::new(start, start + 10),
        kind,
        family,
        tag,
        hot,
        element_count: None,
    }
}

/// Return a fixed display-only fixture path; no file is created or required there.
#[cfg(test)]
pub(crate) fn test_input_path() -> std::path::PathBuf {
    std::path::PathBuf::from("/tmp/cost-fixture")
}
