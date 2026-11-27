//! Single-source AIR compatibility advice for `faber check --air`.
//!
//! `advisory_rows` peels frontmatter, lexes, parses, checks CLI annotations, and runs semantic
//! analysis with Rust-target pass defaults. It retains that run's coherent HIR, type table,
//! interner, presentation, and lane metadata; definition identities never cross source units.
//! Unannotated top-level functions receive a hypothetical AIR mapping, while real lane mappings
//! are preserved. Unroll and purity gates run on clones because they can rewrite HIR and symbols.
//!
//! Rows retain source order. Numeric/tensor signatures are classified using local and reachable
//! callee reasons; calls outside the unit are not assigned invented callee blockers. These are
//! advisory rows, not analyzed-module or validated-MIR proof tokens: the presence of semantic HIR
//! is sufficient here even when the semantic result contains errors. Front-end failures suppress
//! the report without producing diagnostics of their own.
//!
//! `commands/mod.rs` owns the ordinary semantic check, JSON Lines adaptation, stdout/stderr, and
//! exit policy. Report verdicts do not change that check's success, though output I/O can fail.
//! This module does not execute user code or write artifacts. Locale loading can read pack data;
//! it uses source frontmatter or the default pack, not the ordinary check's manifest/CLI config.

use radix::module::hir::visit::{HirVisitor, walk_expr};
use radix::module::hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirItemKind, HirIteraMode,
};
use radix::module::lexer::Span;
use radix::module::semantic::passes::{air_purity, air_unroll};
use radix::module::semantic::tensor_type_directed::is_tensor_type;
use radix::module::semantic::{
    PassConfig, Primitive, RadixLane, SemanticError, Type, TypeId, TypeTable,
};
use std::collections::{HashMap, HashSet};

/// Verdict for one top-level function under a synthetic AIR-lane mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AirVerdict {
    /// A numeric/tensor signature has no reported reasons under this synthetic mapping.
    /// This is not a promise of successful compilation, differentiation, or execution.
    Admissible,
    /// A numeric/tensor signature has at least one reported reason: a local gate refusal,
    /// a reachable callee blocker, or an unresolved-callee boundary note.
    WouldReject,
    /// No parameter or return type is numeric or tensor typed. This classification takes
    /// precedence even when the gate produced reasons retained on the row.
    NotATarget,
}

impl AirVerdict {
    /// Census label derived from verdict and real lane-mapping presence. The admissible labels
    /// distinguish an existing annotation from a hypothetical one; `ADMISSIBLE-KERNEL` is a
    /// report label, not independent proof of kernel metadata or device admission.
    pub(crate) fn census_label(self, annotated: bool) -> &'static str {
        match (self, annotated) {
            (Self::Admissible, true) => "ADMISSIBLE-KERNEL",
            (Self::Admissible, false) => "ADMISSIBLE-ONE-AWAY",
            (Self::WouldReject, _) => "WOULD-REJECT",
            (Self::NotATarget, _) => "NOT-A-TARGET",
        }
    }
}

/// One rejection reason with its rule id, source location, and attribution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AirReason {
    /// Gate rule identifier: the diagnostic's `issue` argument, with the
    /// decline `causa` folded in for `itera_loop` (`itera_loop:<causa>`).
    /// Callee-closure reasons instead carry the phrase "blocked by callee"
    /// followed by the callee's name and its rule. `callee-unresolved` denotes a `non_air_call`
    /// boundary note, not a known cause inside the callee; an absent `issue` becomes `air`.
    pub rule: String,
    /// One plus the newline count before `start` in the supplied raw source; an out-of-bounds
    /// start yields 1. Gate spans are body-relative and no frontmatter offset is added here,
    /// so this is not a reliable raw-file line number when frontmatter is present.
    pub line: usize,
    /// Inclusive byte offset from the parsed body, not a character index. Frontmatter bytes
    /// are not added back for machine rows.
    pub start: u32,
    /// Exclusive byte offset in the same body-relative coordinate space as `start`.
    pub end: u32,
    /// Whether the reason is attributed through a callee's blocker rather
    /// than the row function's own body.
    pub via_callee: bool,
}

/// One report row: a function, its verdict, and its reasons. Rendered as one
/// text line by `render_report` and as one JSON object by the `--json`
/// writer in the command module. Rows contain owned display data, not references into HIR arenas.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AirRow {
    /// Source-level function name.
    pub name: String,
    /// Gate verdict under the synthetic mapping.
    pub verdict: AirVerdict,
    /// Whether any real lane mapping exists for this definition, not necessarily AIR.
    /// `false` means the report inserted the hypothetical mapping.
    pub annotated: bool,
    /// Local reasons first, ranked by refusal category; then deduplicated, separately ranked
    /// callee-closure reasons; then unresolved boundary notes in gate order. Empty means no
    /// reported reasons, not necessarily that this signature is an AIR target.
    pub reasons: Vec<AirReason>,
    /// Non-blocking context for the row (for example the `itera ab` unroll
    /// budget on an admissible row); `None` when the verdict needs no
    /// qualifier.
    pub note: Option<String>,
}

/// The unit-local facts needed to attribute AIR blockers without crossing a
/// module boundary. Calls are already resolved in HIR as definition identities;
/// an identity absent from this table is deliberately not treated as a callee
/// with an inferred blocker.
#[derive(Debug, Clone)]
struct FunctionRecord {
    /// Identity in this unit's HIR; joins the map used for callee
    /// attribution.
    def_id: DefId,
    /// Source name for display.
    name: String,
    /// Whether any parameter or the return type is numeric or tensor typed;
    /// non-numeric functions are `NotATarget` rows.
    numeric: bool,
    /// Whether a real lane annotation was present (the synthetic overlay
    /// does not count).
    annotated: bool,
    /// Whether the body contains an `itera ab` loop, which the AIR lane
    /// would unroll within `air_unroll::UNROLL_BUDGET`.
    has_itera_ab: bool,
    /// Gate reasons contained by the enclosing item's span, including its signature and body.
    own_reasons: Vec<AirReason>,
    /// Boundary notes raised by `non_air_call` gate errors: the callee is
    /// not AIR-mapped in this report, so no blocker can be attributed —
    /// kept as a note rather than an invented blocker.
    unresolved_reasons: Vec<AirReason>,
    /// Definition identities of directly called functions (path callees;
    /// method calls are gate refusals, not attribution edges).
    calls: Vec<DefId>,
}

/// The single blocker chosen to represent a callee closure: the callee's
/// name plus the reason that ranked first among its own and transitive
/// blockers.
#[derive(Debug, Clone, PartialEq, Eq)]
struct RootBlocker {
    /// Display name of the function whose local reason is the root cause.
    name: String,
    /// Unwrapped gate rule, before adding the caller-facing attribution phrase.
    rule: String,
    /// Line calculation copied from the original local reason.
    line: usize,
    /// Body-relative start byte of the original reason, not the call site.
    start: u32,
    /// Exclusive end byte paired with `start`.
    end: u32,
}

/// Usage refusal printed by the command dispatcher for package-shaped AIR requests.
/// The advisory implementation accepts one source string, not a package graph.
pub const PACKAGE_AIR_MESSAGE: &str = "error: `faber check --air` package mode is not supported yet; use `faber check --air <single-file.fab>`";

/// Header written even for an empty text report. Verdicts follow the current gate implementation,
/// so the table is an observation rather than a fixed target-support guarantee.
pub const AIR_REPORT_HEADER: &str =
    "air lane advisory report — reflects the live gate; verdicts track gate changes";

/// Compute owned advisory rows for top-level functions in one raw UTF-8 source document.
///
/// `name` labels source-preparation errors; it does not load a file or provide package import
/// contracts. Frontmatter selects an embedded reader pack; without it the driver default pack
/// applies. `device_mode` controls helper inference in this separate semantic run, not execution.
///
/// `None` means frontmatter/pack preparation, lexing, parsing, CLI analysis, or semantic HIR
/// production failed. Failures are not rendered here. Semantic diagnostics are not checked once
/// HIR exists, so `Some` does not certify a clean check. `Some(empty)` means no top-level function
/// items were found. Successful rows preserve HIR item order and carry only owned display facts.
/// Gate errors become reasons rather than an error return; no user code is run.
#[must_use]
pub fn advisory_rows(
    name: &str,
    source: &str,
    device_mode: radix::module::driver::DeviceMode,
) -> Option<Vec<AirRow>> {
    // The source's own `+++ locale = "…" +++` declaration wins; a source with
    // no declared locale reads the no-locale default (`en`). A pack that fails
    // to load yields no report.
    let peeled = radix::module::driver::peel_raw_source(name, source).ok()?;
    let declared = peeled
        .frontmatter
        .as_ref()
        .and_then(radix::module::driver::FileFrontmatter::locale);
    let code_pack = match declared {
        Some(locale_id) => faber_cli::package::embedded_conversion_locale_pack(locale_id).ok()?,
        None => faber_cli::package::embedded_conversion_locale_pack(
            faber_cli::package::DEFAULT_CODE_LOCALE,
        )
        .ok()?,
    };
    let lex_result = radix::module::lexer::lex_with_locale_pack(peeled.body, &code_pack);
    if !lex_result.success() {
        return None;
    }
    let mut parsed = radix::module::parser::parse(lex_result);
    if !parsed.errors.is_empty() {
        return None;
    }
    let program = parsed.program.take()?;
    let mut interner = parsed.interner;
    let cli_analysis = radix::cli::analyze(&program, &interner);
    if !cli_analysis.errors.is_empty() {
        return None;
    }
    let mut config = PassConfig::for_target(radix::module::codegen::Target::HirRust);
    config.infer_kernel_helpers = device_mode == radix::module::driver::DeviceMode::Eligible;
    let result = radix::module::semantic::analyze_with_cli(
        &program,
        &config,
        &mut interner,
        cli_analysis.program.as_ref(),
    );
    // Keep one coherent semantic run for the gate inputs; mere HIR availability is the report's
    // continuation condition, not the ordinary compiler's success predicate.
    let hir = result.hir?;

    // Synthetic lane map: real annotations preserved, every unannotated
    // top-level function overlaid with the AIR lane.
    let mut lanes = result.radix_lanes.clone();
    let mut functions = Vec::new();
    for item in &hir.items {
        let HirItemKind::Function(function) = &item.kind else {
            continue;
        };
        if lanes.lane_for(item.def_id).is_none() {
            lanes.insert(item.def_id, RadixLane::Air);
        }
        functions.push((item.def_id, item.span, function));
    }

    // Gate re-run on cloned artifacts: `air_unroll` mutates in place, so it
    // must never see the real pipeline's `hir`/`interner`.
    let mut hir_clone = hir.clone();
    let mut presentation_clone = result.presentation.clone();
    let mut interner_clone = interner.clone();
    let mut gate_errors = air_unroll::unroll_with_resolver(
        &mut hir_clone,
        &mut presentation_clone,
        &lanes,
        &mut interner_clone,
        &result.types,
        Some(&result.resolver),
    )
    .err()
    .unwrap_or_default();
    // Match the compiler pipeline: purity assumes unroll succeeded for every loop that needs
    // expansion, so do not analyze a partially rewritten HIR after an unroll error.
    if !gate_errors.iter().any(SemanticError::is_error) {
        gate_errors.extend(
            air_purity::check_with_resolver(
                &mut hir_clone,
                &mut lanes,
                &mut interner_clone,
                &result.types,
                Some(&result.resolver),
            )
            .err()
            .unwrap_or_default(),
        );
    }

    let mut records = Vec::new();
    for (def_id, span, function) in functions {
        let annotated = result.radix_lanes.lane_for(def_id).is_some();
        let name = interner.resolve(function.name).to_owned();
        let numeric = signature_is_numeric_or_tensor(function, &result.types);
        let mut calls = CallFinder::default();
        if let Some(body) = function.body.as_ref() {
            calls.visit_block(body);
        }

        let mut own_reasons = Vec::new();
        let mut unresolved_reasons = Vec::new();
        // Gates can reject a signature as well as its body. Attribute against the whole item
        // span so those reasons do not disappear from the advisory view.
        for err in gate_errors
            .iter()
            .filter(|err| span_contains(span, err.span))
        {
            let reason = AirReason {
                rule: error_rule(err),
                line: line_of(source, err.span),
                start: err.span.start,
                end: err.span.end,
                via_callee: false,
            };
            if reason.rule == "non_air_call" {
                // A non-AIR call is a boundary fact, not evidence about the
                // callee's body. Keep it as an unresolved note rather than
                // inventing a blocker from an unavailable module.
                unresolved_reasons.push(AirReason {
                    rule: "callee-unresolved".to_owned(),
                    line: reason.line,
                    start: reason.start,
                    end: reason.end,
                    via_callee: false,
                });
            } else {
                own_reasons.push(reason);
            }
        }
        rank_reasons(&mut own_reasons);
        records.push(FunctionRecord {
            def_id,
            name,
            numeric,
            annotated,
            has_itera_ab: contains_itera_ab(function.body.as_ref()),
            own_reasons,
            unresolved_reasons,
            calls: calls.0,
        });
    }

    let records_by_def: HashMap<DefId, FunctionRecord> = records
        .iter()
        .cloned()
        .map(|record| (record.def_id, record))
        .collect();
    let mut rows = Vec::new();
    for record in records {
        let mut reasons = record.own_reasons.clone();
        let mut closure_reasons = Vec::new();
        for callee in &record.calls {
            let mut visiting = HashSet::default();
            if let Some(blocker) = first_blocker_for(*callee, &records_by_def, &mut visiting) {
                closure_reasons.push(AirReason {
                    rule: format!("blocked by callee `{}`: {}", blocker.name, blocker.rule),
                    line: blocker.line,
                    start: blocker.start,
                    end: blocker.end,
                    via_callee: true,
                });
            }
        }
        dedupe_reasons(&mut closure_reasons);
        rank_reasons(&mut closure_reasons);
        reasons.extend(closure_reasons);
        // Boundary notes carry no claim about a callee's body, so keep them behind actionable
        // blockers. They still make this reason list nonempty for verdict selection below.
        reasons.extend(record.unresolved_reasons.clone());

        let (verdict, note) = if !record.numeric {
            (
                AirVerdict::NotATarget,
                Some("no numeric/tensor input or output — nothing to differentiate".to_owned()),
            )
        } else if !reasons.is_empty() {
            (AirVerdict::WouldReject, None)
        } else {
            let note = record
                .has_itera_ab
                .then(|| format!("itera ab unrolls (budget {})", air_unroll::UNROLL_BUDGET));
            (AirVerdict::Admissible, note)
        };
        rows.push(AirRow {
            name: record.name,
            verdict,
            annotated: record.annotated,
            reasons,
            note,
        });
    }
    Some(rows)
}

/// HIR visitor collecting the definition identities of directly called
/// functions, so blocker attribution can close over the unit's call graph.
#[derive(Default)]
struct CallFinder(Vec<DefId>);

impl HirVisitor for CallFinder {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Call(callee, _, _, _) = &expr.kind
            && let HirExpressionKind::Path(def_id) = &callee.kind
        {
            self.0.push(*def_id);
        }
        walk_expr(self, expr);
    }
}

/// Depth-first search for one best-ranked local reason reachable from `def_id`.
///
/// Missing records and non-numeric signatures yield `None`. `visiting` is the active recursion
/// path: a cycle-closing edge contributes nothing, but other reasons in the recursive component
/// can still be found. Removing an identity on return lets independent paths inspect shared
/// callees. Category ties keep discovery order, with this function's own reasons considered first;
/// the caller requests one root cause per direct callee rather than every transitive reason.
fn first_blocker_for(
    def_id: DefId,
    records: &HashMap<DefId, FunctionRecord>,
    visiting: &mut HashSet<DefId>,
) -> Option<RootBlocker> {
    let record = records.get(&def_id)?;
    // A non-target callee is not evidence that its caller is blocked. The
    // report only closes over functions that themselves claim an AIR-relevant
    // numeric/tensor signature.
    if !record.numeric || !visiting.insert(def_id) {
        return None;
    }

    let mut candidates = record
        .own_reasons
        .iter()
        .filter(|reason| reason.rule != "callee-unresolved")
        .map(|reason| RootBlocker {
            name: record.name.clone(),
            rule: reason.rule.clone(),
            line: reason.line,
            start: reason.start,
            end: reason.end,
        })
        .collect::<Vec<_>>();
    for callee in &record.calls {
        if let Some(blocker) = first_blocker_for(*callee, records, visiting) {
            candidates.push(blocker);
        }
    }
    visiting.remove(&def_id);

    candidates.sort_by_key(|candidate| reason_bucket(&candidate.rule));
    candidates.into_iter().next()
}

/// Remove duplicate closure reasons: several call sites of one callee each
/// surface the same root blocker, and the row keeps the first occurrence.
fn dedupe_reasons(reasons: &mut Vec<AirReason>) {
    let mut unique = Vec::with_capacity(reasons.len());
    for reason in reasons.drain(..) {
        if !unique.contains(&reason) {
            unique.push(reason);
        }
    }
    *reasons = unique;
}

/// Stable-sort reasons by diagnostic category, retaining gate order within each category. The
/// fallback is deliberate: a newly named reason must remain visible but must not outrank a known
/// category. An empty slice is unchanged; local and callee lists are ranked separately.
pub(crate) fn rank_reasons(reasons: &mut [AirReason]) {
    reasons.sort_by_key(|reason| reason_bucket(&reason.rule));
}

/// Display tier of one rule id: 0 effect refusals (no local spelling change
/// can fix them), 1 structural boundaries, 2 syntax/transform rules a source
/// edit can address, 3 anything unrecognized. The tiers order the report;
/// they are not a gate input.
fn reason_bucket(rule: &str) -> u8 {
    let base = rule.split(':').next().unwrap_or(rule);
    match base {
        // Effects: these cannot become AIR dataflow by a local spelling tweak.
        "mori" | "diagnostic_output" | "input_read" | "runtime_assertion" => 0,
        // Structural: the AIR companion or representational boundary is
        // missing, including unknown-trip-count control flow.
        "async_function"
        | "generator_function"
        | "cede/await/yield"
        | "cli_mounted_function"
        | "runtime_provided_binding"
        | "missing_body"
        | "non_air_call"
        | "method_call"
        | "tensor_method_receiver"
        | "kernel_device_function"
        | "loop"
        | "dum_loop"
        | "itera_loop"
        | "breakable_block"
        | "recoverable_handler"
        | "iace"
        | "expression_ad" => 1,
        // Syntax/transform tier: the source form can be made explicit or
        // moved to one of the admitted dataflow surfaces.
        "defaulted_parameter"
        | "expression_statement"
        | "named_call_arg"
        | "spread_call_arg"
        | "runtime_conversion"
        | "air_store_not_proven"
        | "air_integer_range_unproven"
        | "reference_place_op"
        | "runtime_variant_check"
        | "mutable_varia"
        | "assignment_mutation"
        | "inc_dec_mutation"
        | "optional_null_chain"
        | "closure"
        | "gradient_expression_unsupported"
        | "tacet"
        | "deferred_local_init" => 2,
        _ => 3,
    }
}

/// Render the text header and each supplied row in order, without reclassifying or sorting it.
///
/// The padding width is the longest name's UTF-8 byte length, not display-column width. Annotated
/// rows carry a marker; reasons show their recorded line, followed by the optional note. An empty
/// slice still writes the header. The caller chooses the sink; this does not flush it.
///
/// # Errors
///
/// Propagates the first sink write error. Output is not atomic: a header, earlier rows, or part of
/// the current row may already have been written when an error is returned.
pub fn render_report(out: &mut dyn std::io::Write, rows: &[AirRow]) -> std::io::Result<()> {
    writeln!(out, "{AIR_REPORT_HEADER}")?;
    let width = rows.iter().map(|row| row.name.len()).max().unwrap_or(0);
    for row in rows {
        write!(
            out,
            "{:<width$}  {:<20}",
            row.name,
            row.verdict.census_label(row.annotated)
        )?;
        if row.annotated {
            write!(out, "annotated ")?;
        }
        let parts: Vec<String> = row
            .reasons
            .iter()
            .map(|reason| format!("{} (l.{})", reason.rule, reason.line))
            .chain(row.note.clone())
            .collect();
        writeln!(out, "{}", parts.join("; "))?;
    }
    Ok(())
}

/// Whether any parameter or the return type is numeric or tensor typed.
fn signature_is_numeric_or_tensor(function: &HirFunction, types: &TypeTable) -> bool {
    function
        .params
        .iter()
        .map(|param| param.ty)
        .chain(function.ret_ty)
        .any(|ty| is_numeric_or_tensor(ty, types))
}

/// Whether `ty` is a tensor or a numeric scalar or word shape, following
/// aliases to their underlying type. `ty` must belong to this run's `types` table; this is a
/// signature classifier, not a proof of differentiability or an examination of the function body.
fn is_numeric_or_tensor(ty: TypeId, types: &TypeTable) -> bool {
    if is_tensor_type(ty, types) {
        return true;
    }
    match types.get(ty) {
        Type::Alias(_, inner) => is_numeric_or_tensor(*inner, types),
        Type::Primitive(Primitive::Numerus | Primitive::Fractus) => true,
        Type::SizedNumeric(Primitive::Numerus | Primitive::Fractus, _) => true,
        Type::ModularWord(_) | Type::SaturatingWord(_) => true,
        _ => false,
    }
}

/// Rule id for one gate error: the `issue` arg, with the decline `causa`
/// folded in for `itera_loop` declines.
fn error_rule(err: &SemanticError) -> String {
    let issue = err
        .args
        .iter()
        .find(|arg| arg.name == "issue")
        .map(|arg| arg.value.clone())
        .unwrap_or_else(|| "air".to_owned());
    if issue == "itera_loop"
        && let Some(causa) = err.args.iter().find(|arg| arg.name == "causa")
    {
        return format!("{issue}:{}", causa.value);
    }
    issue
}

/// 1-based line of `span` in `source`, counted from the newlines before the
/// span start. A span past the end of the source clamps to line 1 instead
/// of panicking.
fn line_of(source: &str, span: Span) -> usize {
    1 + source
        .as_bytes()
        .get(..span.start as usize)
        .map(|prefix| prefix.iter().filter(|&&byte| byte == b'\n').count())
        .unwrap_or(0)
}

/// Whether `inner` lies within `outer`: both are half-open byte spans,
/// compared by their start and end offsets.
fn span_contains(outer: Span, inner: Span) -> bool {
    outer.start <= inner.start && inner.end <= outer.end
}

/// Whether any `itera ab` occurs in the original body, before synthetic-gate unrolling.
/// An absent body produces no unroll note, and traversal includes nested expression blocks.
fn contains_itera_ab(body: Option<&HirBlock>) -> bool {
    let Some(body) = body else {
        return false;
    };
    let mut finder = IteraAbFinder(false);
    finder.visit_block(body);
    finder.0
}

/// HIR visitor that flags the presence of any `itera ab` loop, which feeds
/// the admissible row's unroll note.
struct IteraAbFinder(bool);

impl HirVisitor for IteraAbFinder {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Itera {
            mode: HirIteraMode::Ab,
            ..
        } = &expr.kind
        {
            self.0 = true;
        }
        walk_expr(self, expr);
    }
}
