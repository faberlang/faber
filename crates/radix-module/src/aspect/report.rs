//! HIR aspect recognition and report construction.
//!
//! Walks checked HIR with a visitor, recognizes aspect candidates
//! (`discerne omnia` exhaustiveness, AIR unroll equivalence, mask
//! neutrality, gate purity), and assembles a deterministic
//! [`HirAspectReport`]. Every candidate becomes a record: `Recognized` when
//! a recognizer admits it, `NotProven` when the shape matched but the
//! structural facts do not establish the aspect, `SkippedCandidate` when
//! this stage will not even attempt it — so nothing recognized silently
//! disappears, and unattemptable shapes stay visible in coverage output.
//!
//! Boundary: input is checked HIR plus the semantic [`TypeTable`], and
//! (only for recognizers that must read a method name) the source
//! [`Interner`]; output is the report. The walk mutates nothing and performs
//! no I/O; recognition gaps are recorded, never raised as errors. Enum-
//! variant facts are borrowed from the exhaustive-match pass
//! (`collect_enum_variants`, `pattern_variant_id`) so aspect recognition
//! and pattern checking agree instead of maintaining a second variant
//! model.
//!
//! Checking is a separate phase: `verifier` implementations consume the
//! report, and `coverage` joins report and results. The report is sorted
//! deterministically (source span, then aspect, record kind, node id), so
//! repeated runs over the same input produce identical output.

use crate::hir::visit::{HirVisitor, walk_expr, walk_item};
use crate::hir::{DefId, HirCasuArm, HirExpression, HirExpressionKind, HirId, HirItem, HirItemKind, HirModule};
use crate::lexer::{Interner, Span};

use super::air_mask_proof::{
    MaskNeutralityFamily, is_additive_body, is_additive_combine, is_integer_zero_seed, reduction_family,
};
use super::air_purity_proof::{GateHoleIssue, GatePurityFinding, PurityTerm, gate_purity_finding};
use super::air_unroll_proof::{UnrollRoute, unroll_route_facts};
use crate::semantic::TypeTable;
use crate::semantic::passes::exhaustive::{collect_enum_variants, enum_def_from_type, pattern_variant_id};
use handroll::{FxHashMap, FxHashSet};

#[cfg(test)]
#[path = "report_test.rs"]
mod tests;

#[cfg(test)]
#[path = "report_corpus_test.rs"]
mod corpus_tests;

/// Build a deterministic aspect report from checked HIR.
///
/// The caller provides the semantic type table so aspect recognition can rely on
/// checked HIR facts instead of re-resolving source names.
///
/// Recognizers that must read a method name (the mask-neutrality family)
/// are inert without an interner, so this entry point produces no
/// mask-neutrality records; use [`report_hir_aspects_with_interner`] when
/// those obligations matter. The in-tree verify service currently uses
/// this interner-free entry point.
#[must_use]
pub fn report_hir_aspects(hir: &HirModule, types: &TypeTable) -> HirAspectReport {
    report_hir_aspects_with_optional_interner(hir, types, None)
}

/// Build an aspect report with source-name resolution available to concrete
/// AIR recognizers.
///
/// Method names are resolved from the checked source table rather than
/// from `Symbol` numbers, which are interner-session identities rather than
/// stable spellings; the mask-neutrality recognizer depends on this to
/// identify its reduction family. The interner-free [`report_hir_aspects`]
/// entry point remains for callers that only need the backend-neutral
/// report.
#[must_use]
pub fn report_hir_aspects_with_interner(hir: &HirModule, types: &TypeTable, interner: &Interner) -> HirAspectReport {
    report_hir_aspects_with_optional_interner(hir, types, Some(interner))
}

// Shared body of the two public entry points. The enum-variant side table
// is built once here because every discerne record needs it and the
// exhaustive-match pass already owns the collection rules.
fn report_hir_aspects_with_optional_interner(
    hir: &HirModule,
    types: &TypeTable,
    interner: Option<&Interner>,
) -> HirAspectReport {
    let enum_variants = collect_enum_variants(hir);
    let mut collector = HirAspectCollector::new(hir, types, enum_variants, interner);
    collector.visit_program(hir);
    collector.finish()
}

/// Entry precondition a report asserts about its input.
///
/// A marker, not a checked fact: the report records what its producer
/// promised so downstream consumers can refuse input that does not match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HirAspectPrecondition {
    /// The caller must provide HIR after the semantic pipeline has
    /// completed: recognizers read checked types and assume recovery is
    /// finished. A missing expression type is recorded as a skip reason
    /// rather than crashing.
    CheckedHir,
}

/// Data-first record of every aspect candidate in one module.
///
/// The report carries no verdicts: recognition only. Checking is a separate
/// step (see `verifier`), and joining report and results is the coverage
/// summarizer's job. Records are sorted on construction (source span, then
/// aspect, record kind, node id; span-less records last) and the API offers
/// no way to break that order afterwards, so two runs over the same input
/// are byte-identical.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HirAspectReport {
    /// Precondition the producer asserts about the input HIR.
    pub precondition: HirAspectPrecondition,
    /// Sorted records; private so a later push cannot break the order.
    records: Vec<HirAspectRecord>,
}

impl HirAspectReport {
    fn new(precondition: HirAspectPrecondition) -> Self {
        Self { precondition, records: Vec::new() }
    }

    #[cfg(test)]
    /// Test-only constructor: adopt pre-built records and apply the public
    /// sort so hand-built reports behave like walked ones.
    pub(crate) fn from_records(precondition: HirAspectPrecondition, records: Vec<HirAspectRecord>) -> Self {
        let mut report = Self { precondition, records };
        report.sort_records();
        report
    }

    #[must_use]
    /// All records in the report's deterministic sort order (see the type
    /// documentation); recognition and skip records interleaved by source
    /// position.
    pub fn records(&self) -> &[HirAspectRecord] {
        &self.records
    }

    // Append during the walk; the public order is established once, in
    // finish(), rather than re-sorting on every push.
    fn push(&mut self, record: HirAspectRecord) {
        self.records.push(record);
    }

    fn sort_records(&mut self) {
        // Span-less records sort last so the report reads in source order.
        self.records.sort_by_key(HirAspectRecord::sort_key);
    }
}

/// One aspect candidate: what was recognized, where, and why it landed in
/// its record kind.
///
/// Plain data — meaning is carried by `record_kind` plus `reason`, and any
/// structural contract a checker needs travels in `detail`. Construct via
/// [`Self::recognized`], [`Self::not_proven`], or
/// [`Self::skipped_candidate`], then optionally [`Self::with_detail`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HirAspectRecord {
    /// Which aspect this record is about.
    pub aspect: HirAspectKind,
    /// Whether a recognizer admitted the candidate, found it structurally
    /// unprovable, or declined to attempt it.
    pub record_kind: HirAspectRecordKind,
    /// Source location of the candidate, or an explicit reason there is
    /// none.
    pub span: HirAspectSpan,
    /// HIR node that produced the record; `None` only for program-level
    /// summaries.
    pub node_id: Option<HirId>,
    /// Machine-readable cause for the record kind. `Recognized` records
    /// carry the placeholder [`HirAspectReason::Recognized`].
    pub reason: HirAspectReason,
    /// Structural contract for checkers; [`HirAspectDetail::None`] when
    /// there is nothing to hand over.
    pub detail: HirAspectDetail,
}

impl HirAspectRecord {
    /// A record a concrete recognizer admitted; a backend may be asked to
    /// discharge it. Starts with no detail — chain [`Self::with_detail`] if
    /// the aspect has a structural contract.
    #[must_use]
    pub fn recognized(aspect: HirAspectKind, span: HirAspectSpan, node_id: Option<HirId>) -> Self {
        Self {
            aspect,
            record_kind: HirAspectRecordKind::Recognized,
            span,
            node_id,
            reason: HirAspectReason::Recognized,
            detail: HirAspectDetail::None,
        }
    }

    /// A candidate this stage will not attempt, with the refusing reason —
    /// for example a `discerne` without `omnia`, or a scrutinee with no
    /// checked type. Coverage shows these as skipped, not failed.
    #[must_use]
    pub fn skipped_candidate(
        aspect: HirAspectKind,
        span: HirAspectSpan,
        node_id: Option<HirId>,
        reason: HirAspectReason,
    ) -> Self {
        Self {
            aspect,
            record_kind: HirAspectRecordKind::SkippedCandidate,
            span,
            node_id,
            reason,
            detail: HirAspectDetail::None,
        }
    }

    /// A candidate whose shape matched the aspect but whose structural
    /// facts do not establish it — for example an `omnia` arm set that
    /// leaves a variant uncovered. Coverage shows these as failed, not
    /// skipped: the obligation exists and is unmet.
    #[must_use]
    pub fn not_proven(
        aspect: HirAspectKind,
        span: HirAspectSpan,
        node_id: Option<HirId>,
        reason: HirAspectReason,
    ) -> Self {
        Self {
            aspect,
            record_kind: HirAspectRecordKind::NotProven,
            span,
            node_id,
            reason,
            detail: HirAspectDetail::None,
        }
    }

    /// Attach the structural contract a checker needs for this record.
    /// Builder-style: consumes and returns the record.
    #[must_use]
    pub fn with_detail(mut self, detail: HirAspectDetail) -> Self {
        self.detail = detail;
        self
    }

    // Total order for the deterministic report: source position first (so
    // the report reads in source order), then aspect, record kind, and node
    // id to break ties between records that share a span.
    fn sort_key(&self) -> HirAspectRecordSortKey {
        HirAspectRecordSortKey {
            span_start: self.span.sort_start(),
            span_end: self.span.sort_end(),
            aspect: self.aspect,
            record_kind: self.record_kind,
            node_id: self.node_id.map_or(u32::MAX, |id| id.0),
        }
    }
}

/// Structural contract handed from recognition to a checker.
///
/// `None` means no contract: either nothing beyond identity was needed, or
/// the record kind never reaches a checker. Each payload mirrors exactly
/// the facts its aspect's proof module consumes, so a checker never has to
/// re-derive facts from HIR.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HirAspectDetail {
    None,

    /// Enum coverage facts for `discerne omnia`: the enum's variants in
    /// declaration order and the subset covered by explicit variant
    /// patterns. Carried on both recognized and not-proven records, so a
    /// consumer can see exactly which variants are missing.
    DiscerneOmnia {
        variants: Vec<DefId>,
        covered: Vec<DefId>,
    },

    /// Structural contract for the mask-neutrality proof: which reduction
    /// family (`reducta` or `cumulata`) the recognized call belongs to.
    /// Consumed by the mask-neutrality proof module.
    MaskNeutrality {
        family: MaskNeutralityFamily,
    },

    /// Structural contract for the unroll-equivalence proof: the settled
    /// unroll route and its lane sequence in source order. Consumed by the
    /// unroll proof module.
    UnrollEquivalence {
        route: UnrollRoute,
        lanes: Vec<i64>,
    },

    /// Structural contract for the gate-purity proof: the translated term
    /// of one admitted declaration. Consumed by the gate-purity proof
    /// module.
    GatePurity {
        term: PurityTerm,
    },

    /// A named gate-hole finding: a shape the mirrored purity gate admits
    /// while the proof model finds an IO or monadic effect. A finding, not
    /// an obligation — the checker reports it as a named failure rather
    /// than downgrading it to an ignorable failed proof.
    GatePurityHole {
        issue: GateHoleIssue,
    },
}

/// The aspect a record or obligation is about.
///
/// Registration here is identity only: each AIR aspect's theorem source is
/// owned by its proof module, and the checker refuses to fabricate a proof
/// for a kind that has none registered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum HirAspectKind {
    /// `discerne omnia` finite coverage over an enum-like scrutinee.
    DiscerneOmnia,

    /// The emitted straight-line unroll preserves the source loop's lane
    /// sequence, source order, and failure behavior. Proof source lives in
    /// `air_unroll_proof`.
    UnrollEquivalence,

    /// Caller-built masks are neutral: zero-fill combines keep the live
    /// prefix and dead suffix unchanged. Proof source lives in
    /// `air_mask_proof`.
    MaskNeutrality,

    /// The admitted gate form inhabits the pure type fragment with no IO
    /// or monadic effects. Proof source lives in `air_purity_proof`.
    GatePurity,
}

/// How far recognition got with one candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum HirAspectRecordKind {
    /// A concrete recognizer accepted this HIR candidate, so a backend may
    /// be asked to discharge it.
    Recognized,

    /// A concrete recognizer found the candidate but the structural facts
    /// do not establish the aspect. Coverage reports this as failed — the
    /// obligation exists and is unmet.
    NotProven,

    /// HIR shape suggests an aspect candidate, but this stage cannot
    /// attempt it (missing checked facts, unsupported shape). Distinct from
    /// `NotProven`: nothing was found wanting, the stage simply declines.
    SkippedCandidate,
}

/// Location of a record, or an explicit reason it has none.
///
/// Byte offsets come from the HIR node's span. Records without a span sort
/// after every spanned record in the report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HirAspectSpan {
    /// Source span carried by the HIR node that produced the record (byte
    /// offsets into the original source).
    Source(Span),

    /// Explicit reason a record has no source span; a span-less record
    /// without a reason is not representable, so each one explains itself.
    NoSpan(HirAspectNoSpanReason),
}

impl HirAspectSpan {
    // Sort position: records without a span sort after every spanned one.
    pub(crate) fn sort_start(&self) -> u32 {
        match self {
            HirAspectSpan::Source(span) => span.start,
            HirAspectSpan::NoSpan(_) => u32::MAX,
        }
    }

    pub(crate) fn sort_end(&self) -> u32 {
        match self {
            HirAspectSpan::Source(span) => span.end,
            HirAspectSpan::NoSpan(_) => u32::MAX,
        }
    }
}

/// Why a record has no source span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HirAspectNoSpanReason {
    /// The record summarizes a whole HIR program rather than a specific
    /// node, so no single span would be honest.
    ProgramSummary,
}

/// Machine-readable cause behind a record kind.
///
/// Skip and not-proven reasons name the refusing fact; recognized records
/// carry the [`Recognized`](HirAspectReason::Recognized) placeholder because
/// acceptance itself is the fact. These are identities for programmatic
/// matching, not localized prose.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HirAspectReason {
    /// Placeholder on `Recognized` records.
    Recognized,

    /// The dispatch is not marked `omnia`.
    NonOmniaDiscerne,

    /// `omnia` was used with anything other than one scrutinee.
    MultipleScrutinees,

    /// The scrutinee is missing checked type information: the input was not
    /// fully typechecked HIR, so recognition declines rather than guessing.
    MissingScrutineeType,

    /// The checked scrutinee type does not resolve to an enum definition.
    NonEnumScrutinee,

    /// The enum definition could not be found in the current HIR item table,
    /// so its variant set is unknown.
    EnumVariantsUnavailable,

    /// At least one reachable `omnia` arm used a pattern other than an
    /// enum-variant path (wildcard, binding, literal), so structural
    /// coverage cannot be claimed for the arm set.
    NonVariantPattern,

    /// At least one enum variant is not covered by an explicit variant
    /// pattern.
    MissingExplicitVariants,

    /// A reduction/scan candidate did not carry its two required arguments
    /// (combine and seed).
    MissingReductionArguments,

    /// A reduction/scan candidate used a non-additive combine shape: not an
    /// addition, or a named function whose body is not a single addition.
    NonAdditiveCombine,

    /// A reduction/scan candidate did not use the explicit integer-zero
    /// seed; a neutral element is never inferred.
    NonNeutralSeed,

    /// A candidate supplied more arguments than the two-argument combine
    /// and seed form (an in-region or otherwise unsupported mask shape).
    UnsupportedMaskShape,
}

// Deterministic tie-breaker key behind the report sort; mirrors the field
// order documented on `HirAspectReport`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct HirAspectRecordSortKey {
    span_start: u32,
    span_end: u32,
    aspect: HirAspectKind,
    record_kind: HirAspectRecordKind,
    node_id: u32,
}

/// One walk over the HIR, pushing one record per recognized candidate.
///
/// `enum_variants` is the side table borrowed from the exhaustive-match
/// pass; `interner` is present only on the source-name route
/// ([`report_hir_aspects_with_interner`]) and gates the mask-neutrality
/// recognizer.
struct HirAspectCollector<'a> {
    hir: &'a HirModule,
    types: &'a TypeTable,
    enum_variants: FxHashMap<DefId, Vec<DefId>>,
    interner: Option<&'a Interner>,
    report: HirAspectReport,
}

impl<'a> HirAspectCollector<'a> {
    fn new(
        hir: &'a HirModule,
        types: &'a TypeTable,
        enum_variants: FxHashMap<DefId, Vec<DefId>>,
        interner: Option<&'a Interner>,
    ) -> Self {
        Self { hir, types, enum_variants, interner, report: HirAspectReport::new(HirAspectPrecondition::CheckedHir) }
    }

    fn finish(mut self) -> HirAspectReport {
        // The public order is established once here, not per-push.
        self.report.sort_records();
        self.report
    }

    fn record_discerne(
        &mut self,
        expr: &HirExpression,
        scrutinees: &[HirExpression],
        arms: &[HirCasuArm],
        exhaustive: bool,
    ) {
        // Coverage is judged only on the checked facts, each missing fact
        // skips with its own reason so the report says what was absent
        // rather than a generic refusal. All skips share push_skipped.
        if !exhaustive {
            self.push_skipped(expr, HirAspectReason::NonOmniaDiscerne);
            return;
        }

        if scrutinees.len() != 1 {
            self.push_skipped(expr, HirAspectReason::MultipleScrutinees);
            return;
        }

        let scrutinee = &scrutinees[0];
        let Some(scrutinee_ty) = scrutinee.ty else {
            self.push_skipped(expr, HirAspectReason::MissingScrutineeType);
            return;
        };
        let Some(enum_def) = enum_def_from_type(scrutinee_ty, self.types) else {
            self.push_skipped(expr, HirAspectReason::NonEnumScrutinee);
            return;
        };
        let Some(expected_variants) = self.enum_variants.get(&enum_def) else {
            self.push_skipped(expr, HirAspectReason::EnumVariantsUnavailable);
            return;
        };

        // Coverage is established only from explicit variant patterns:
        // `covered` intersects the enum's variants with the arm set so a
        // stray variant path for another enum cannot inflate it. A wildcard
        // or binding arm could cover anything, so its presence makes the
        // whole arm set structurally unprovable (NonVariantPattern) instead
        // of silently counting as full coverage.
        let coverage = explicit_variant_coverage(arms);
        let covered_variants = expected_variants
            .iter()
            .copied()
            .filter(|variant| coverage.covered_variants.contains(variant))
            .collect::<Vec<_>>();
        let detail = HirAspectDetail::DiscerneOmnia { variants: expected_variants.clone(), covered: covered_variants };
        let reason = if coverage.has_non_variant_pattern {
            Some(HirAspectReason::NonVariantPattern)
        } else if expected_variants
            .iter()
            .any(|variant| !coverage.covered_variants.contains(variant))
        {
            Some(HirAspectReason::MissingExplicitVariants)
        } else {
            None
        };

        let record = match reason {
            Some(reason) => HirAspectRecord::not_proven(
                HirAspectKind::DiscerneOmnia,
                HirAspectSpan::Source(expr.span),
                Some(expr.id),
                reason,
            )
            .with_detail(detail),
            None => HirAspectRecord::recognized(
                HirAspectKind::DiscerneOmnia,
                HirAspectSpan::Source(expr.span),
                Some(expr.id),
            )
            .with_detail(detail),
        };
        self.report.push(record);
    }

    fn record_mask_neutrality(
        &mut self,
        expr: &HirExpression,
        method: crate::lexer::Symbol,
        args: &[crate::hir::HirCallArg],
    ) {
        // The proof family is identified by method name, and `Symbol`
        // numbers are interner-session identities — without the interner the
        // family cannot be established, so the candidate is left unrecorded
        // rather than guessed at.
        let Some(interner) = self.interner else {
            return;
        };
        let method_name = interner.resolve(method);
        let Some(family) = reduction_family(method_name) else {
            return;
        };

        // Argument contract: combine first, seed second — the two-argument
        // form the mask proof admits. Extra arguments mean an in-region mask
        // the proof does not model; fewer mean the shape is incomplete.
        let detail = HirAspectDetail::MaskNeutrality { family };
        let reason = if args.len() > 2 {
            Some(HirAspectReason::UnsupportedMaskShape)
        } else if args.len() != 2 {
            Some(HirAspectReason::MissingReductionArguments)
        } else if !is_additive_combine_in_program(&args[0].expr, self.hir) {
            Some(HirAspectReason::NonAdditiveCombine)
        } else if !is_integer_zero_seed(&args[1].expr) {
            Some(HirAspectReason::NonNeutralSeed)
        } else {
            None
        };

        let record = match reason {
            Some(reason) => HirAspectRecord::not_proven(
                HirAspectKind::MaskNeutrality,
                HirAspectSpan::Source(expr.span),
                Some(expr.id),
                reason,
            )
            .with_detail(detail),
            None => HirAspectRecord::recognized(
                HirAspectKind::MaskNeutrality,
                HirAspectSpan::Source(expr.span),
                Some(expr.id),
            )
            .with_detail(detail),
        };
        self.report.push(record);
    }

    fn record_unroll_equivalence(
        &mut self,
        expr: &HirExpression,
        mode: crate::hir::HirIteraMode,
        coordinates: &[(DefId, crate::lexer::Symbol)],
        source: &HirExpression,
    ) {
        // Decline shapes carry no proof obligation — the unroll pass emits
        // nothing for them — so only settled route facts produce a record.
        // Recognized-always: a settled route's lane sequence is itself the
        // structural contract the proof consumes.
        let Some(facts) = unroll_route_facts(mode, coordinates.len(), source, self.types) else {
            return;
        };
        self.report.push(
            HirAspectRecord::recognized(
                HirAspectKind::UnrollEquivalence,
                HirAspectSpan::Source(expr.span),
                Some(expr.id),
            )
            .with_detail(HirAspectDetail::UnrollEquivalence { route: facts.route, lanes: facts.lanes }),
        );
    }

    fn record_gate_purity(&mut self, item: &HirItem, function: &crate::hir::HirFunction) {
        // Decline shapes (outside the v1 subset, or forms the gate itself
        // rejects) carry no purity obligation. A gate hole is a named
        // finding in the report — never a suppressed failure.
        let detail = match gate_purity_finding(function) {
            GatePurityFinding::Admitted(term) => HirAspectDetail::GatePurity { term },
            GatePurityFinding::GateHole { issue } => HirAspectDetail::GatePurityHole { issue },
            GatePurityFinding::NoObligation => return,
        };
        self.report.push(
            HirAspectRecord::recognized(HirAspectKind::GatePurity, HirAspectSpan::Source(item.span), Some(item.id))
                .with_detail(detail),
        );
    }

    // Only the discerne recognizer produces skip records: the AIR
    // recognizers decline silently (no record) rather than recording a
    // skip, because their declines carry no candidate at all.
    fn push_skipped(&mut self, expr: &HirExpression, reason: HirAspectReason) {
        self.report.push(HirAspectRecord::skipped_candidate(
            HirAspectKind::DiscerneOmnia,
            HirAspectSpan::Source(expr.span),
            Some(expr.id),
            reason,
        ));
    }
}

/// Admit a combine argument by shape: an inline additive closure, or a
/// named function whose body the module proves is a single addition.
///
/// A named path is admitted only after resolving it against the module's
/// items: the low-level recognizer never trusts an uninspected path,
/// because the proof claims the combine is addition and only the resolved
/// body can establish that.
fn is_additive_combine_in_program(expr: &HirExpression, hir: &HirModule) -> bool {
    let HirExpressionKind::Path(def_id) = expr.kind else {
        return is_additive_combine(expr);
    };

    let Some(item) = hir.items.iter().find(|item| item.def_id == def_id) else {
        return false;
    };
    let HirItemKind::Function(function) = &item.kind else {
        return false;
    };
    let Some(body) = &function.body else {
        return false;
    };

    // A block body is judged by its value: the tail expression, or the
    // last `redde` statement when there is no tail. Scanning in reverse
    // stops at the first value-producing statement either way.
    if let Some(expr) = body.expr.as_deref() {
        return is_additive_body(expr);
    }

    body.statements
        .iter()
        .rev()
        .find_map(|statement| match &statement.kind {
            crate::hir::HirStatementKind::Redde(Some(expr)) => Some(is_additive_body(expr)),
            _ => None,
        })
        == Some(true)
}

// Gate purity is item-level (one record per function item); the other
// aspects are expression-level and hook into visit_expr below.
impl HirVisitor for HirAspectCollector<'_> {
    fn visit_item(&mut self, item: &HirItem) {
        if let HirItemKind::Function(function) = &item.kind {
            self.record_gate_purity(item, function);
        }
        walk_item(self, item);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Discerne { scrutinees, arms, exhaustive } = &expr.kind {
            self.record_discerne(expr, scrutinees, arms, *exhaustive);
        }
        if let HirExpressionKind::MethodCall(_, method, _, args, _) = &expr.kind {
            self.record_mask_neutrality(expr, *method, args);
        }
        if let HirExpressionKind::Itera { mode, coordinates, iter: source, .. } = &expr.kind {
            self.record_unroll_equivalence(expr, *mode, coordinates, source);
        }

        walk_expr(self, expr);
    }
}

/// Variant coverage of an arm set, counted from explicit variant patterns
/// only; any other pattern marks the arm set structurally unprovable.
struct ExplicitVariantCoverage {
    /// Variants named by at least one arm pattern.
    covered_variants: FxHashSet<DefId>,
    /// Whether any arm used a non-variant pattern (wildcard, binding,
    /// literal).
    has_non_variant_pattern: bool,
}

fn explicit_variant_coverage(arms: &[HirCasuArm]) -> ExplicitVariantCoverage {
    let mut covered_variants = FxHashSet::default();
    let mut has_non_variant_pattern = false;

    for arm in arms {
        for pattern in &arm.patterns {
            if let Some(variant) = pattern_variant_id(pattern) {
                covered_variants.insert(variant);
            } else {
                has_non_variant_pattern = true;
            }
        }
    }

    ExplicitVariantCoverage { covered_variants, has_non_variant_pattern }
}
