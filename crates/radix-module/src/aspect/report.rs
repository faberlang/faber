//! Read-only recognition of verification aspects in one checked HIR module.
//!
//! Inputs are a module, its matching semantic `TypeTable`, and optionally its `Interner` for
//! method-name recognition. IDs must belong to those companion tables and type-wrapper chains must
//! terminate. This stage assumes semantic analysis has completed; it does not validate that
//! precondition or re-typecheck the tree. It returns owned records and proof-model detail without
//! mutating HIR, emitting diagnostics, performing I/O, or executing the source program.
//!
//! Each `Discerne` expression yields a recognized, not-proven, or skipped record. AIR recognizers
//! are narrower: mask records require an interner and a known reduction method; unroll and purity
//! shapes outside their models yield no record. An empty report therefore means no recorded
//! aspects, not complete verification. Enum variant lists and pattern-head extraction reuse the
//! semantic exhaustive-match helpers, but this collector tests only explicit variant heads, not
//! payload-pattern coverage. Variant lists include only top-level enums in this module.
//!
//! `air_*_proof` modules own structural recognizers and proof-source generation. This collector
//! assembles their facts into records, sorted by span start/end, aspect, record kind, and node ID
//! (missing spans last; ties retain visit order). `verifier` consumes recognized records;
//! `coverage` retains recognition failures and joins positional checker results. Recognition is not
//! a proof verdict, nor confirmation that an AIR lowering pass actually transformed the candidate.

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
/// Supply HIR after successful semantic analysis and its own semantic type
/// table. Recognition borrows these inputs and copies only report facts; it
/// neither validates arena coherence nor changes the module. Missing facts
/// become a skip or no record, depending on the recognizer. Empty output is
/// valid and is not evidence of complete coverage.
///
/// Recognizers that must read a method name (the mask-neutrality family)
/// are inert without an interner, so this entry point produces no
/// mask-neutrality records; use [`report_hir_aspects_with_interner`] when
/// those obligations matter. The in-tree verify service currently uses
/// this interner-free entry point.
///
/// # Panics
///
/// May panic if a referenced type ID is outside `types`. Recursive type
/// wrappers must terminate; this entry point does not check malformed arenas.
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
/// identify its reduction family. All symbols inspected must belong to
/// `interner`; all type IDs must belong to `types`, as in [`report_hir_aspects`].
/// The returned report owns its facts and does not borrow these arenas.
/// No recognition diagnostics or tool invocations occur. Supplying an
/// interner enables mask recognition, not proof checking or AIR eligibility
/// validation of the receiver.
///
/// # Panics
///
/// May panic on out-of-range type IDs or symbols resolved through the wrong
/// interner. Recursive type wrappers must terminate.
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
/// promised. Current recognition, checking, and summarization do not validate
/// this marker; it cannot substitute for successful semantic analysis.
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
/// no way to break that order afterwards. Equal sort keys preserve traversal
/// order. Two runs over the same coherent input produce equal report values;
/// this type does not define a wire encoding. An empty record list means no
/// recognized or reportable candidates, not a successful proof.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HirAspectReport {
    /// Precondition the producer asserts about the input HIR, not a validation
    /// token. Changing this field does not analyze or validate the records.
    pub precondition: HirAspectPrecondition,
    /// Sorted records; private so a later push cannot break the order.
    records: Vec<HirAspectRecord>,
}

impl HirAspectReport {
    /// Start an empty accumulator; only the collector can append production records.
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
    /// position. Empty means no candidates were recorded; AIR declines may be
    /// absent entirely. Returned records borrow the report, not the input HIR.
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
/// [`Self::skipped_candidate`], then optionally [`Self::with_detail`]. Public
/// fields and builders do not enforce consistency between kind, reason, and
/// detail; callers constructing records must preserve those relationships.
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
    /// Originating node in the input HIR namespace; `None` for records without
    /// an individual node, such as program-level summaries. The collector
    /// currently always supplies a node; callers may construct summary records.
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
    /// the aspect has a structural contract. This only sets fields: it does
    /// not run a recognizer, and missing detail is not proof evidence.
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
    /// checked type. Coverage shows these as skipped, not failed. The caller
    /// supplies the reason; it is not checked against the aspect or record kind.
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
    /// skipped: the obligation exists and is unmet. The caller supplies the
    /// reason; no structural check is performed by this constructor.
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

    /// Replace proof-model detail, consuming and returning the record.
    /// The caller must choose detail appropriate to `aspect` and `record_kind`;
    /// no compatibility check or proof generation happens here.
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
    /// No proof-model payload was attached. This is the builders' default,
    /// not confirmation that the aspect needs no structural facts.
    None,

    /// Enum coverage facts for `discerne omnia`: the enum's variants in
    /// declaration order and the subset covered by explicit variant
    /// patterns. Carried on both recognized and not-proven records, so a
    /// consumer can see exactly which variants are missing.
    DiscerneOmnia {
        /// Complete local enum variant list in declaration order; an empty
        /// vector denotes an enum with no variants, not an unknown definition.
        variants: Vec<DefId>,
        /// Expected variants whose heads appeared in patterns, in declaration
        /// order without repetitions. Payload exhaustiveness is not examined.
        /// Empty means no expected variant head was found.
        covered: Vec<DefId>,
    },

    /// Structural contract for the mask-neutrality proof: which reduction
    /// family (`reducta` or `cumulata`) the recognized call belongs to.
    /// Consumed by the mask-neutrality proof module.
    MaskNeutrality {
        /// Reduction or scan family selected from the resolved method spelling.
        family: MaskNeutralityFamily,
    },

    /// Structural contract for the unroll-equivalence proof: the settled
    /// unroll route and its lane sequence in source order. Consumed by the
    /// unroll proof module.
    UnrollEquivalence {
        /// Literal-range or statically shaped source route admitted by the recognizer.
        route: UnrollRoute,
        /// Enumerated lane values in source order; empty represents zero iterations.
        lanes: Vec<i64>,
    },

    /// Structural contract for the gate-purity proof: the translated term
    /// of one admitted declaration. Consumed by the gate-purity proof
    /// module.
    GatePurity {
        /// Owned structural translation, not an executable HIR body or proof of
        /// callee behavior outside the model.
        term: PurityTerm,
    },

    /// A named gate-hole finding: a shape the mirrored purity gate admits
    /// while the proof model finds an IO or monadic effect. A finding, not
    /// an obligation — the checker reports it as a named failure rather
    /// than downgrading it to an ignorable failed proof.
    GatePurityHole {
        /// Named discrepancy between the mirrored gate and the purity model.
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
    /// Explicit variant-head coverage for one enum scrutinee in `discerne omnia`.
    /// The Lean backend emits `True` for this kind; it does not independently
    /// encode the enum or arm set in a theorem.
    DiscerneOmnia,

    /// Structural correspondence between a loop's recognized lane sequence
    /// and its modeled straight-line expansion, including order and abort
    /// behavior. Does not prove numeric-body or emitted-code semantics.
    UnrollEquivalence,

    /// Appending caller-supplied zeros preserves the modeled additive fold
    /// result; the scan family uses the same fold projection. No floating-point
    /// identity or complete scan implementation is proved.
    MaskNeutrality,

    /// A translated scalar/let/call term inhabits the model's pure fragment
    /// without IO or monadic effects; also tags named gate-hole findings.
    /// Does not certify arbitrary source callees or target execution.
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
/// Byte offsets come from the HIR node's span. Records without a span use
/// `u32::MAX` for both sort offsets, placing them after ordinary source spans.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HirAspectSpan {
    /// Source span carried by the HIR node that produced the record (byte
    /// offsets in the same source coordinate space as the input HIR). This
    /// module does not adjust spans for peeled frontmatter or other origins.
    Source(Span),

    /// Explicit reason a record has no source span; a span-less record
    /// without a reason is not representable, so each one explains itself.
    NoSpan(HirAspectNoSpanReason),
}

impl HirAspectSpan {
    /// Start offset for sorting; `u32::MAX` places absent spans after ordinary offsets.
    pub(crate) fn sort_start(&self) -> u32 {
        match self {
            HirAspectSpan::Source(span) => span.start,
            HirAspectSpan::NoSpan(_) => u32::MAX,
        }
    }

    /// End-offset tie-breaker using the same absent-span sentinel as `sort_start`.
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

    /// At least one arm pattern had no extractable variant head (for example,
    /// wildcard, binding, literal, or `Or`). The collector inspects all arm
    /// patterns, without a reachability or payload-pattern analysis.
    NonVariantPattern,

    /// At least one enum variant is not covered by an explicit variant
    /// pattern.
    MissingExplicitVariants,

    /// A reduction/scan candidate did not carry its two required arguments
    /// (combine and seed).
    MissingReductionArguments,

    /// The combine was neither an additive closure nor a local function path
    /// with an additive result expression. Bodies containing float literals
    /// are refused; this shape check does not establish parameter dependence.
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
    /// Original module for resolving local named combine functions by `DefId`.
    hir: &'a HirModule,
    /// Matching semantic arena for scrutinee and static loop-source types.
    types: &'a TypeTable,
    /// Local enum definitions mapped to variant IDs in declaration order.
    enum_variants: FxHashMap<DefId, Vec<DefId>>,
    /// Matching symbol table; absence disables mask-method recognition entirely.
    interner: Option<&'a Interner>,
    /// Traversal-order accumulator, sorted only when the walk finishes.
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

    /// Freeze traversal order into the public report order after all nested visits finish.
    fn finish(mut self) -> HirAspectReport {
        // The public order is established once here, not per-push.
        self.report.sort_records();
        self.report
    }

    /// Classify every dispatch, using explicit local enum heads only. Missing
    /// prerequisites skip; missing heads or unsupported patterns are not proven.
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

    /// Attach the narrow additive/zero contract to recognized method spellings.
    /// The receiver and AIR-region eligibility are not checked by this collector.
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
        // form the mask proof admits. Extra arguments exceed that model;
        // fewer leave it incomplete. No mask origin is inferred from arity.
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

    /// Preserve a loop-head lane sequence when the route recognizer supplies one.
    /// No record is made for a decline; this does not inspect the loop body.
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

    /// Record one translated function or named gate hole; methods nested in other
    /// item kinds are not independently classified by `visit_item`.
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
/// local named function whose result expression is an addition with no float literal.
///
/// A named path is admitted only after resolving it against the module's
/// items: the low-level recognizer never trusts an uninspected path,
/// because an unresolved function identity says nothing about its body.
/// This helper does not verify parameter use, preceding statements, or the
/// purity of addition operands; it is a shape filter, not a function-equivalence proof.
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

    // Prefer the tail expression, otherwise use the last top-level value-return.
    // Other statements and earlier returns are not modeled here, so this check
    // cannot on its own establish the named function's behavior on every path.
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
    /// literal, or disjunction). Variant payload subpatterns are not inspected.
    has_non_variant_pattern: bool,
}

/// Deduplicate variant heads from all arm patterns. Reusing the semantic
/// helper preserves alias/type-test head handling, but deliberately does not
/// expand disjunctions or prove that a variant's payload domain is covered.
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
