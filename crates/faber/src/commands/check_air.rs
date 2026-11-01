//! Advisory AIR-lane compatibility report for `faber check --air`.
//!
//! Re-runs the live gate (`air_unroll` + `air_purity`) over a synthetic lane
//! map — every unannotated top-level function overlaid with
//! `RadixLane::Air`, real annotations preserved — on cloned artifacts so the
//! mutating unroll pass never touches the real pipeline result. Report-only:
//! verdicts never change exit status or diagnostics.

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
    /// The gates raise no blocker for this function: an air-lane variant
    /// of it (`@ radix lane "air"`) would be admitted. Boundary notes
    /// (unresolved callees) may still accompany the row; they are not
    /// blockers.
    Admissible,
    /// At least one gate reason is attributed to this function — its own
    /// body or a resolved callee — so an air-lane variant would be refused.
    WouldReject,
    /// Nothing numeric or tensor-typed flows in or out of the function, so
    /// AIR differentiation is not a goal for it and the gates were not
    /// evaluated as blockers.
    NotATarget,
}

impl AirVerdict {
    /// Census tier label for one row: the verdict plus the row's annotation
    /// state split the admissible tier into kernel entry vs one annotation
    /// away; the other verdicts are annotation-independent.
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
    /// followed by the callee's name and its rule.
    pub rule: String,
    /// 1-based line of the offending construct, for the human table.
    pub line: usize,
    /// Start of the half-open byte span of the offending construct, for
    /// machine rows.
    pub start: u32,
    /// End of the half-open byte span of the offending construct.
    pub end: u32,
    /// Whether the reason is attributed through a callee's blocker rather
    /// than the row function's own body.
    pub via_callee: bool,
}

/// One report row: a function, its verdict, and its reasons. Rendered as one
/// text line by [`render_report`] and as one JSON object by the `--json`
/// writer in the command module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AirRow {
    /// Source-level function name.
    pub name: String,
    /// Gate verdict under the synthetic mapping.
    pub verdict: AirVerdict,
    /// Whether the function carries a real lane annotation; `false` means
    /// the row describes the hypothetical mapping the report overlays.
    pub annotated: bool,
    /// Blockers in display order: the function's own reasons and its
    /// callee-closure reasons ranked together, with boundary notes last.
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
    /// Gate reasons whose spans fall inside this function's own body.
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
    name: String,
    rule: String,
    line: usize,
    start: u32,
    end: u32,
}

/// Advisory AIR report is single-file only for now (pattern of the package
/// check message).
pub const PACKAGE_AIR_MESSAGE: &str = "error: `faber check --air` package mode is not supported yet; use `faber check --air <single-file.fab>`";

/// Header shown above the table. Snapshot honesty: the report reflects the
/// live gate, so verdicts legitimately change when gate rulings change.
pub const AIR_REPORT_HEADER: &str =
    "air lane advisory report — reflects the live gate; verdicts track gate changes";

/// Compute the advisory report for one source file.
///
/// Returns `None` when the file does not reach semantic analysis cleanly
/// (lex/parse/CLI errors) — the plain check pipeline already reported those,
/// and a report over a broken module would be noise.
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
        None => radix::module::driver::default_code_pack(&radix::module::driver::Config::default())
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
    let unroll_errors = air_unroll::unroll(
        &mut hir_clone,
        &mut presentation_clone,
        &lanes,
        &mut interner_clone,
        &result.types,
    )
    .err()
    .unwrap_or_default();
    let purity_errors = air_purity::check(
        &mut hir_clone,
        &mut lanes,
        &mut interner_clone,
        &result.types,
    )
    .err()
    .unwrap_or_default();
    let mut gate_errors = unroll_errors;
    gate_errors.extend(purity_errors);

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
        // Boundary notes are intentionally last: they carry no claim about a
        // callee's body and must not outrank an actionable local blocker.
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

/// Depth-first search for the best-ranked blocker reachable from `def_id`
/// through resolved calls. `visiting` breaks cycles (a recursive call yields
/// no blocker). Non-numeric callees are skipped — a function that is not an
/// AIR target cannot block its caller — and one root blocker is returned per
/// closure so a row names one root cause per callee rather than every
/// transitive reason.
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

/// Order the live gate's reasons by the settled ruling tiers. The final
/// fallback is deliberate: a newly named reason must remain visible, but it
/// must not outrank a reason whose bucket is known.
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

/// Render the report table to `out` (one line per row, `name VERDICT [annotated] reasons/note`).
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
/// aliases to their underlying type.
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
