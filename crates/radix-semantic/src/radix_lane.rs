//! Compiler-owned lane requests and backward-companion identities from parsed annotations.
//!
//! `collect` runs after declaration collection, companion predeclaration, and name resolution,
//! before AST-to-HIR lowering. The program, resolver, interner, and predeclared companion names
//! must belong to the same analysis. The output maps primal function `DefId`s to explicit lane
//! requests and optional backward facts; no default lane is chosen for unmarked functions.
//! Companion symbols use the same interner, and predeclared IDs are reused so resolved source
//! calls and later generated functions refer to one definition.
//!
//! Lane extraction accepts dedicated, statement, and braced carriers; backward extraction
//! accepts statement carriers only. Function statement annotations precede declaration
//! annotations in the combined list. Class declarations and members receive placement checks,
//! but bodies and arbitrary nested statements are not traversed. Function annotations also
//! receive strict braced type-domain and unknown statement-directive checks. Statement-level
//! contract marks are delegated to `radix_contract`; this is not a general annotation validator.
//!
//! Any collected error discards the partial table and returns structured semantic diagnostics.
//! An absent resolver binding is silently omitted: declaration identity is an upstream
//! obligation, and lookup does not verify the symbol's kind. Inputs are borrowed unchanged;
//! there is no file I/O, process execution, or resolver mutation.
//!
//! These facts do not prove target availability, type correctness, or differentiability.
//! The coordinator in `lib.rs` next lowers HIR and attaches signatures in
//! `passes::companion_signature`; later passes and the module driver enforce lane policy
//! and generate bodies. This module neither selects a backend nor differentiates a function.
//! Public insertion and snapshot restoration bypass collection's checks. Restored companion
//! identities require coherent allocator state before any further allocation.

use crate::passes::companion_predeclare::CompanionPredeclarations;
use crate::{Resolver, SemanticError, SemanticErrorKind};
use handroll::FxHashMap;
use radix_hir::DefId;
use radix_lexer::{Interner, Span, TokenKind};
use radix_syntax::{
    Annotation, AnnotationKind, AnnotationView, ClassMemberKind, InvalidAnnotationView, Program,
    StmtKind, braced_radix_lane_view_strict, braced_radix_typus_view_strict,
};

/// Requested compiler route for a function, not proof that a target supports that route.
///
/// Collection accepts only the spellings returned by [`Self::as_str`]. Compatibility with
/// a selected target and the function's eligibility are checked outside this module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadixLane {
    /// Request AIR processing, including the route used to generate backward companions.
    Air,
    /// Request the MIR-backed route rather than direct HIR source emission.
    Mir,
    /// Request direct HIR processing without establishing backend support for the function.
    HirDirect,
}

impl RadixLane {
    /// Return the canonical annotation value: `air`, `mir`, or `hir-direct`.
    ///
    /// The returned static string requires no interner and is also used in diagnostics.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Air => "air",
            Self::Mir => "mir",
            Self::HirDirect => "hir-direct",
        }
    }
}

/// Request to generate a named backward function for a primal function.
///
/// [`collect`] accepts the statement annotation `@ radix backward "name"` only together
/// with [`RadixLane::Air`]. This record carries identity and selection data, not a generated
/// body or a checked gradient signature. Direct construction does not enforce that pairing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RadixBackward {
    /// Generated function's name, resolved with the primal program's interner.
    pub companion_name: radix_lexer::Symbol,
    /// Companion identity in the primal's definition namespace, normally predeclared.
    ///
    /// `DefId::INVALID` requests allocation when passed to `insert_backward`; the parser
    /// uses that sentinel until collection installs a predeclared or newly allocated ID.
    pub companion_def_id: DefId,
    /// Explicit trainable-parameter names in written `wrt` order, using the primal's interner.
    ///
    /// `None` expresses no explicit selection: every differentiable parameter takes a
    /// gradient slot in primal declaration order. `Some` lists the selected parameters in
    /// the order the companion's gradient tuple returns them; unselected parameters still
    /// take part in forward propagation but receive no slot. Insertion/restoration do not
    /// validate names; `collect` rejects names absent from the primal.
    pub selected_params: Option<Vec<radix_lexer::Symbol>>,
    /// Request for a paired forward-with-saves companion, from the braced fields
    /// `forward_saved = "name"` and the optional `saves_type = "TypeName"`.
    ///
    /// `None` is a plain companion: `(primals..., upstream) -> (grads...)`. `Some`
    /// gives the saved pair `forward_saved(primals...) -> (Y, Saves)` and
    /// `backward(primals..., Saves, upstream) -> (grads...)`, where `Saves` is the
    /// opaque bundle type [`RadixForwardSaved::saves_def_id`] identifies.
    pub forward_saved: Option<RadixForwardSaved>,
}

/// Request to generate a forward-with-saves companion for a primal function.
///
/// The braced carrier `@ radix { lane = "air", backward = "b", forward_saved = "f",
/// saves_type = "S" }` produces this record together with its
/// [`RadixBackward`]. It carries identity, not a generated body or the saved set:
/// the saved intermediates are the `wrt`-pruned VJP's minimal live set, chosen when
/// the bodies are generated. Direct construction does not enforce that pairing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RadixForwardSaved {
    /// Generated forward-with-saves function's name, in the primal program's interner.
    pub companion_name: radix_lexer::Symbol,
    /// Forward-with-saves identity in the primal's definition namespace, normally
    /// predeclared alongside the backward companion.
    ///
    /// `DefId::INVALID` requests allocation when passed to `insert_backward`.
    pub companion_def_id: DefId,
    /// Identity of the opaque saves bundle type: the nominal type
    /// `Type::Struct(saves_def_id)` both companions share. Distinct primals have
    /// distinct saves types, so bundles do not interbreed.
    pub saves_def_id: DefId,
    /// The name `saves_type` gives the bundle type, so programs can spell it in
    /// `lista<Saves>` or a record field. `None` keeps the type inferred-only.
    pub saves_type: Option<radix_lexer::Symbol>,
}

/// Lane requests and backward facts keyed by primal function identity within one analysis.
///
/// The default is an empty table with companion index zero. [`collect`] establishes the
/// AIR/backward pairing, but the public mutators do not: callers extending or restoring
/// metadata must preserve that relationship and use IDs from the same definition namespace.
/// Companion symbols require the matching interner. Hash-map iteration order is unspecified.
#[derive(Debug, Clone, Default)]
pub struct RadixLaneMetadata {
    /// Explicit requests only; absence does not select a default lane here.
    lanes: FxHashMap<DefId, RadixLane>,
    /// Keyed by the primal, not by the generated companion.
    backward: FxHashMap<DefId, RadixBackward>,
    /// Materialized numeric-generic instances keyed by `(template DefId, ordered witnesses)`.
    /// Tracks generated-instance provenance across specialization rounds so reuse never
    /// depends on matching arbitrary authored functions by name string.
    numeric_instances: FxHashMap<(DefId, Vec<crate::GenericWitness>), DefId>,
    /// Next low-bit companion index; explicit IDs do not advance this wrapping counter.
    /// This is allocator state, not a count of backward rows, and snapshots omit it.
    next_companion_id: u32,
}

impl RadixLaneMetadata {
    /// Set a function's lane, replacing an earlier request without diagnosing a conflict.
    ///
    /// `def_id` must identify a function in the table's analysis. No resolver lookup or
    /// target check occurs, and any existing backward row is left unchanged.
    pub fn insert(&mut self, def_id: DefId, lane: RadixLane) {
        self.lanes.insert(def_id, lane);
    }

    /// Return the explicit lane request for this primal; `None` means no lane row exists.
    ///
    /// An absent row is not an error and does not imply any particular downstream default.
    #[must_use]
    pub fn lane_for(&self, def_id: DefId) -> Option<RadixLane> {
        self.lanes.get(&def_id).copied()
    }

    /// Iterate explicit primal/lane pairs in unspecified order, or yield nothing if empty.
    ///
    /// Use [`Self::snapshot`] when numeric definition order is required.
    pub fn iter(&self) -> impl Iterator<Item = (DefId, RadixLane)> + '_ {
        self.lanes.iter().map(|(&def_id, &lane)| (def_id, lane))
    }

    /// Clone lane rows with their backward facts, sorted by ascending primal `DefId`.
    ///
    /// An analyzed-HIR artifact needs both the route and companion identity to resume
    /// processing. `None` means that primal has no backward row. Backward-only rows are
    /// omitted because the lane map drives this join; an empty lane map yields an empty
    /// snapshot. The allocation counter is not included, and IDs/symbols still require
    /// their companion definition namespace and interner when serialized or restored.
    #[must_use]
    pub fn snapshot(&self) -> Vec<(DefId, RadixLane, Option<RadixBackward>)> {
        let mut entries = self
            .lanes
            .iter()
            .map(|(&def_id, &lane)| (def_id, lane, self.backward.get(&def_id).cloned()))
            .collect::<Vec<_>>();
        entries.sort_by_key(|(def_id, _, _)| def_id.0);
        entries
    }

    /// Restore lane and backward rows without validating IDs, symbols, or lane pairing.
    ///
    /// Entries are processed in input order using the insertion methods; callers should
    /// provide unique primal IDs. `None` adds no backward row and does not clear an earlier
    /// one for a repeated primal. An empty input returns the default table.
    ///
    /// Explicit companion IDs are preserved but do not advance the allocator. Before later
    /// allocating companions, seed it with [`Self::set_next_companion_id`] past all restored
    /// indices, not with a high-bit-encoded definition ID. A carried `DefId::INVALID` instead
    /// triggers allocation during restoration, before the caller can reseed; mixing such
    /// entries with explicit IDs can collide. This is reconstruction, not snapshot validation
    /// or an ID-remapping operation.
    pub fn from_snapshot(
        entries: impl IntoIterator<Item = (DefId, RadixLane, Option<RadixBackward>)>,
    ) -> Self {
        let mut metadata = Self::default();
        for (def_id, lane, backward) in entries {
            metadata.insert(def_id, lane);
            if let Some(backward) = backward {
                metadata.insert_backward(def_id, backward);
            }
        }
        metadata
    }

    /// Set a primal's backward facts, replacing any earlier row.
    ///
    /// `DefId::INVALID` in the record requests a companion ID from this table's counter;
    /// any other ID is preserved without advancing the counter. The caller must seed the
    /// counter past existing companions and keep it below `0x7fff_ffff` to avoid the invalid
    /// sentinel or reuse. Index `0x7fff_ffff` encodes `DefId::INVALID`; the allocator does not
    /// diagnose exhaustion or skip it. No collision, AIR-lane, parameter-name, or resolver
    /// check occurs, and replacement does not reclaim the previous companion's ID.
    pub fn insert_backward(&mut self, def_id: DefId, mut backward: RadixBackward) {
        // Predeclaration binds source calls before this pass. Preserve that identity;
        // only synthesized or otherwise unallocated records need the local allocator.
        if backward.companion_def_id == DefId::INVALID {
            let companion_id = self.allocate_companion_def_id();
            backward.companion_def_id = companion_id;
        }
        // The saved pair's forward companion and its saves type take the same
        // allocator, in that order, when no predeclared identity arrived.
        if let Some(forward_saved) = backward.forward_saved.as_mut() {
            if forward_saved.companion_def_id == DefId::INVALID {
                forward_saved.companion_def_id = self.allocate_companion_def_id();
            }
            if forward_saved.saves_def_id == DefId::INVALID {
                forward_saved.saves_def_id = self.allocate_companion_def_id();
            }
        }
        self.backward.insert(def_id, backward);
    }

    /// Combine the counter with the companion high bit, then advance with wrapping arithmetic.
    ///
    /// This shares the predeclaration allocator's encoding, but has no global collision or
    /// exhaustion check. Uniqueness depends on the caller's seed and available low-bit range.
    fn allocate_companion_def_id(&mut self) -> DefId {
        let id = DefId(self.next_companion_id | 0x8000_0000);
        self.next_companion_id = self.next_companion_id.wrapping_add(1);
        id
    }

    /// Replace the next low-bit companion index; this is not a full encoded `DefId`.
    ///
    /// Supply an unused index beyond every existing companion allocation and below
    /// `0x7fff_ffff`. The value is stored unchecked, even if it moves the counter backwards.
    /// Collection seeds it after predeclaration; restored tables need equivalent seeding
    /// before allocating additional companions.
    pub fn set_next_companion_id(&mut self, id: u32) {
        self.next_companion_id = id;
    }

    /// Borrow the primal's backward facts, or return `None` when no row exists.
    ///
    /// This does not look up a companion by its own ID or check that the primal has a lane.
    #[must_use]
    pub fn backward_for(&self, def_id: DefId) -> Option<&RadixBackward> {
        self.backward.get(&def_id)
    }

    /// Iterate primal IDs and borrowed backward facts in unspecified order.
    ///
    /// This visits backward-only rows too; an empty backward map yields no entries.
    pub fn iter_backward(&self) -> impl Iterator<Item = (DefId, &RadixBackward)> + '_ {
        self.backward
            .iter()
            .map(|(&def_id, backward)| (def_id, backward))
    }

    /// Return generated companion source names keyed by the synthesized identities.
    ///
    /// These names are carried in lane metadata because companions are not HIR declarations.
    /// The supplied interner must be the one owning every `companion_name` symbol.
    #[must_use]
    pub fn generated_companion_spellings(&self, interner: &Interner) -> FxHashMap<DefId, String> {
        self.backward
            .values()
            .map(|backward| {
                (
                    backward.companion_def_id,
                    interner.resolve(backward.companion_name).to_owned(),
                )
            })
            .collect()
    }

    /// Whether any backward row exists, regardless of lane rows or generated-body availability.
    #[must_use]
    pub fn has_backward(&self) -> bool {
        !self.backward.is_empty()
    }

    /// Return the previously materialized numeric-generic instance for `(template, witnesses)`,
    /// if this analysis has already created one.
    #[must_use]
    pub fn numeric_instance(
        &self,
        template: DefId,
        witnesses: &[crate::GenericWitness],
    ) -> Option<DefId> {
        self.numeric_instances
            .get(&(template, witnesses.to_vec()))
            .copied()
    }

    /// Record provenance for a materialized numeric-generic instance so later specialization
    /// rounds reuse it by originating template and witnesses rather than by name spelling.
    pub fn insert_numeric_instance(
        &mut self,
        template: DefId,
        witnesses: Vec<crate::GenericWitness>,
        instance: DefId,
    ) {
        self.numeric_instances
            .insert((template, witnesses), instance);
    }
}

/// Collect lane and backward annotations into a new definition-keyed side table.
///
/// Provide a program whose declarations have been collected and resolved, its interner,
/// and companion predeclarations from that same program. Function annotations on both the
/// statement and declaration are examined, in that order. A matching predeclared companion
/// name reuses its ID; otherwise the table allocates one after the predeclared range. The
/// predeclaration map is trusted without checking its resolver symbol. Functions missing
/// from the resolver are silently omitted; present bindings are not checked for function kind,
/// so success alone does not prove resolver completeness or correct symbol classification.
///
/// Only top-level statements are traversed. Classes have placement checks on their
/// declaration, members, and method annotations; this is not a recursive body validator.
/// No inputs are mutated. An annotation-free program returns an empty table. The counter
/// starts one past `max_companion_index`, even for an empty predeclaration batch whose maximum
/// defaults to zero; that seed is not derived from the number of registered names.
///
/// # Errors
///
/// Returns accumulated [`SemanticError`]s with `AnnotationInvalid` kind for malformed forms,
/// duplicate lane/backward requests (even identical lanes), unsupported placements, unknown
/// statement directives on functions, invalid braced type-domain forms on functions, and
/// backward requests without an AIR lane. Other declaration kinds receive lane/backward
/// placement checks rather than the full function directive-name/type-domain scan. Contract
/// validation receives statement annotations only; member and function-declaration annotation
/// lists are not submitted to that validator here. No partial metadata is returned on error;
/// later type, target, and differentiation checks are separate.
///
/// # Panics
///
/// Panics if an inspected annotation symbol is outside `interner`'s range. A different
/// interner with in-range symbols can instead silently misinterpret the annotations.
pub fn collect(
    program: &Program,
    resolver: &Resolver,
    interner: &Interner,
    companion_predeclarations: &CompanionPredeclarations,
) -> Result<RadixLaneMetadata, Vec<SemanticError>> {
    let mut metadata = RadixLaneMetadata::default();
    metadata.set_next_companion_id(
        companion_predeclarations
            .max_companion_index
            .wrapping_add(1),
    );
    let mut errors = Vec::new();

    for stmt in &program.statements {
        match &stmt.kind {
            StmtKind::Func(decl) => {
                let annotations = stmt
                    .annotations
                    .iter()
                    .chain(decl.annotations.iter())
                    .collect::<Vec<_>>();
                let lane = collect_lane_from_annotations(&annotations, interner, &mut errors);
                let backward =
                    collect_backward_from_annotations(&annotations, interner, &mut errors);
                if let Some(backward) = backward.as_ref() {
                    reject_unknown_wrt_params(decl, backward, stmt.span, interner, &mut errors);
                }

                // Lane and backward parsers deliberately skip other directives. Validate
                // statement directive names separately so unknown ones cannot disappear.
                validate_radix_directives_for_annotations(&annotations, interner, &mut errors);
                crate::radix_contract::validate_declaration(
                    &stmt.annotations,
                    false,
                    interner,
                    &mut errors,
                );

                // A companion requires the AIR route; keep this relationship out of the
                // independent parsers so predeclaration can reuse them without insertion.
                if backward.is_some() && lane != Some(RadixLane::Air) {
                    errors.push(radix_backward_error(
                        stmt.span,
                        radix_diagnostics::DiagnosticId::ConflictingBackwardWithoutAir,
                    ));
                }

                if let Some(def_id) = resolver.lookup(decl.name.name) {
                    if let Some(l) = lane {
                        metadata.insert(def_id, l);
                    }
                    if let Some(b) = backward
                        && lane == Some(RadixLane::Air)
                    {
                        // Predeclaration's ID is already embedded in resolved source calls.
                        // Allocating another here would split one companion across identities.
                        let bw = if let Some(&pre_def_id) =
                            companion_predeclarations.by_name.get(&b.companion_name)
                        {
                            RadixBackward {
                                companion_name: b.companion_name,
                                companion_def_id: pre_def_id,
                                selected_params: b.selected_params.clone(),
                                forward_saved: b.forward_saved.map(|saved| RadixForwardSaved {
                                    companion_def_id: companion_predeclarations
                                        .by_name
                                        .get(&saved.companion_name)
                                        .copied()
                                        .unwrap_or(saved.companion_def_id),
                                    saves_def_id: companion_predeclarations
                                        .saves_types
                                        .get(&saved.companion_name)
                                        .copied()
                                        .unwrap_or(saved.saves_def_id),
                                    ..saved
                                }),
                            }
                        } else {
                            b
                        };
                        metadata.insert_backward(def_id, bw);
                    }
                }
            }
            StmtKind::Class(decl) => {
                collect_class_annotations(stmt, decl, interner, &mut errors);
            }
            _ => {
                crate::radix_contract::validate_declaration(
                    &stmt.annotations,
                    matches!(stmt.kind, StmtKind::Interface(_)),
                    interner,
                    &mut errors,
                );
                reject_unsupported_radix_annotations(
                    &stmt.annotations,
                    interner,
                    "declaration",
                    &mut errors,
                );
                reject_unsupported_radix_backward_annotations(
                    &stmt.annotations,
                    interner,
                    "declaration",
                    &mut errors,
                );
            }
        }
    }

    if errors.is_empty() {
        Ok(metadata)
    } else {
        Err(errors)
    }
}

/// Check class and member placements without descending into method bodies.
///
/// Lane/backward metadata is keyed to top-level functions, so class declarations and
/// both annotation carriers on methods are rejection sites rather than collection sites.
/// Only the class statement's list is submitted to contract-role validation; this helper
/// does not establish contract-role placement validity for members or method declarations.
fn collect_class_annotations(
    stmt: &radix_syntax::Stmt,
    decl: &radix_syntax::ClassDecl,
    interner: &Interner,
    errors: &mut Vec<SemanticError>,
) {
    crate::radix_contract::validate_declaration(&stmt.annotations, false, interner, errors);
    reject_unsupported_radix_annotations(&stmt.annotations, interner, "genus declaration", errors);
    reject_unsupported_radix_backward_annotations(
        &stmt.annotations,
        interner,
        "genus declaration",
        errors,
    );
    for member in &decl.members {
        reject_unsupported_radix_annotations(&member.annotations, interner, "genus member", errors);
        reject_unsupported_radix_backward_annotations(
            &member.annotations,
            interner,
            "genus member",
            errors,
        );
        if let ClassMemberKind::Method(method) = &member.kind {
            reject_unsupported_radix_annotations(
                &method.annotations,
                interner,
                "genus method",
                errors,
            );
            reject_unsupported_radix_backward_annotations(
                &method.annotations,
                interner,
                "genus method",
                errors,
            );
        }
    }
}

/// Parse all lane carriers, appending diagnostics for malformed forms and duplicates.
///
/// The first valid lane is retained after a duplicate diagnostic. A malformed lane or
/// braced type-domain annotation suppresses the result entirely, even if another lane was
/// valid. `None` can therefore mean absent or invalid; callers must inspect `errors`.
/// Predeclaration reuses this parser but discards diagnostics; `collect` reports them.
pub(crate) fn collect_lane_from_annotations(
    annotations: &[&Annotation],
    interner: &Interner,
    errors: &mut Vec<SemanticError>,
) -> Option<RadixLane> {
    let mut lane: Option<RadixLane> = None;
    let mut invalid = false;

    for annotation in annotations {
        if let Some(error) = invalid_radix_typus_annotation(annotation, interner) {
            invalid = true;
            errors.push(error);
            continue;
        }
        match lane_from_annotation(annotation, interner) {
            LaneParse::Parsed(parsed) => {
                if let Some(existing) = lane {
                    errors.push(
                        radix_lane_error(
                            annotation.span,
                            radix_diagnostics::DiagnosticId::ConflictingLane,
                        )
                        .with_arg("existing", existing.as_str())
                        .with_arg("parsed", parsed.as_str()),
                    );
                } else {
                    lane = Some(parsed);
                }
            }
            LaneParse::Error(error) => {
                invalid = true;
                errors.push(error);
            }
            LaneParse::Skip => {}
        }
    }

    if invalid {
        // Keep collecting every malformed annotation, but do not expose partial
        // metadata from a declaration whose directive set is invalid.
        None
    } else {
        lane
    }
}

/// Turn lane-parser matches and malformed forms into placement errors at their annotation span.
///
/// Valid non-lane directives are skipped; parser errors also count as matches, so a malformed
/// `@ radix` statement can be rejected here without first identifying a valid lane value.
fn reject_unsupported_radix_annotations(
    annotations: &[Annotation],
    interner: &Interner,
    placement: &str,
    errors: &mut Vec<SemanticError>,
) {
    for annotation in annotations {
        if is_radix_lane_annotation(annotation, interner) {
            errors.push(
                radix_lane_error(
                    annotation.span,
                    radix_diagnostics::DiagnosticId::UnsupportedPlacement,
                )
                .with_arg("placement", placement),
            );
        }
    }
}

/// Distinguish a lane value, a recognized malformed carrier, and an unrelated annotation.
enum LaneParse {
    /// One valid lane value; the surrounding annotation set may still contain errors.
    Parsed(RadixLane),
    /// A carrier claimed by lane parsing but not suitable for metadata insertion.
    Error(SemanticError),
    /// Another annotation family or directive, left for its owning validator.
    Skip,
}

/// Normalize statement, braced, and dedicated syntax carriers through the same value parser.
///
/// Strict braced views preserve malformed-field diagnostics instead of treating bad lane
/// syntax as an absent annotation. Strict braced type-domain errors and declaration-level
/// AIR/backward pairing checks remain separate.
fn lane_from_annotation(annotation: &Annotation, interner: &Interner) -> LaneParse {
    match &annotation.kind {
        AnnotationKind::Statement(stmt) => {
            match radix_lane_statement(annotation.span, stmt, interner) {
                StmtLaneParse::Parsed(view) => {
                    parse_radix_lane_value(view.lane, view.span, interner).into()
                }
                StmtLaneParse::Error(error) => LaneParse::Error(error),
                StmtLaneParse::Skip => LaneParse::Skip,
            }
        }
        AnnotationKind::Braced(braced) => match braced_radix_lane_view_strict(braced, interner) {
            AnnotationView::Valid(view) => {
                parse_radix_lane_value(view.lane, view.span, interner).into()
            }
            AnnotationView::Malformed(error) => LaneParse::Error(invalid_annotation_error(error)),
            AnnotationView::Absent => LaneParse::Skip,
        },
        AnnotationKind::RadixLane(lane) => {
            parse_radix_lane_value(lane.lane, annotation.span, interner).into()
        }
        _ => LaneParse::Skip,
    }
}

/// Return only malformed braced type-domain diagnostics; valid or unrelated forms yield `None`.
///
/// Lane collection must not publish a request from a declaration whose braced compiler
/// metadata is malformed, even when that malformed annotation is not itself a lane request.
fn invalid_radix_typus_annotation(
    annotation: &Annotation,
    interner: &Interner,
) -> Option<SemanticError> {
    let AnnotationKind::Braced(braced) = &annotation.kind else {
        return None;
    };
    match braced_radix_typus_view_strict(braced, interner) {
        AnnotationView::Valid(_) | AnnotationView::Absent => None,
        AnnotationView::Malformed(error) => Some(invalid_annotation_error(error)),
    }
}

/// Statement-carrier parse result before the interned lane value is checked.
enum StmtLaneParse {
    /// Structurally valid carrier; its lane string still requires value validation.
    Parsed(radix_syntax::RadixLaneView),
    /// Missing or malformed tokens in a statement claimed by this parser.
    Error(SemanticError),
    /// Another family or identifier directive; no diagnostic is owned here.
    Skip,
}

/// Recognize a statement family/directive and require one string-valued lane argument.
///
/// Non-radix families and other identifier directives are skips. Missing or non-identifier
/// directives are errors; extra arguments share the non-string-value diagnostic.
fn radix_lane_statement(
    annotation_span: Span,
    stmt: &radix_syntax::AnnotationStmt,
    interner: &Interner,
) -> StmtLaneParse {
    if !stmt
        .family
        .is_some_and(radix_syntax::AnnotationFamily::is_faber_or_radix)
    {
        return StmtLaneParse::Skip;
    }
    let Some(directive) = stmt.args.first() else {
        return StmtLaneParse::Error(radix_annotation_error(
            annotation_span,
            radix_diagnostics::DiagnosticId::MissingDirective,
            "@ radix",
        ));
    };
    let TokenKind::Ident(symbol) = directive.kind else {
        return StmtLaneParse::Error(radix_annotation_error(
            directive.span,
            radix_diagnostics::DiagnosticId::UnknownDirective,
            "@ radix",
        ));
    };
    if interner.resolve(symbol) != "lane" {
        // Not a lane directive — silently skip so other parsers (e.g. backward)
        // can handle this annotation. Unknown directives are caught by the
        // @ radix annotation-level validation.
        return StmtLaneParse::Skip;
    }
    let Some(value) = stmt.args.get(1) else {
        return StmtLaneParse::Error(radix_lane_error(
            annotation_span,
            radix_diagnostics::DiagnosticId::MissingLaneValue,
        ));
    };
    if stmt.args.len() > 2 {
        return StmtLaneParse::Error(radix_lane_error(
            value.span,
            radix_diagnostics::DiagnosticId::NotStringLaneValue,
        ));
    }
    match value.kind {
        TokenKind::String(lane) => StmtLaneParse::Parsed(radix_syntax::RadixLaneView {
            lane,
            span: value.span,
        }),
        _ => StmtLaneParse::Error(radix_lane_error(
            value.span,
            radix_diagnostics::DiagnosticId::NotStringLaneValue,
        )),
    }
}

/// Whether the lane parser claims the annotation, including its malformed-carrier cases.
fn is_radix_lane_annotation(annotation: &Annotation, interner: &Interner) -> bool {
    matches!(
        lane_from_annotation(annotation, interner),
        LaneParse::Parsed(_) | LaneParse::Error(_)
    )
}

// Keep value validation independent of the syntax carrier that supplied the symbol.
impl From<Result<RadixLane, SemanticError>> for LaneParse {
    fn from(result: Result<RadixLane, SemanticError>) -> Self {
        match result {
            Ok(parsed) => LaneParse::Parsed(parsed),
            Err(error) => LaneParse::Error(error),
        }
    }
}

/// Accept only the three canonical lane strings; unknown values carry their text in the error.
fn parse_radix_lane_value(
    lane: radix_lexer::Symbol,
    span: Span,
    interner: &Interner,
) -> Result<RadixLane, SemanticError> {
    match interner.resolve(lane) {
        "air" => Ok(RadixLane::Air),
        "mir" => Ok(RadixLane::Mir),
        "hir-direct" => Ok(RadixLane::HirDirect),
        other => Err(
            radix_lane_error(span, radix_diagnostics::DiagnosticId::UnknownLane)
                .with_arg("lane", other),
        ),
    }
}

/// Give a lane failure its annotation-family argument while preserving the selected source span.
fn radix_lane_error(span: Span, id: radix_diagnostics::DiagnosticId) -> SemanticError {
    radix_annotation_error(span, id, "@ radix lane")
}

/// Give a backward failure the same structured diagnostic shape as other radix metadata.
fn radix_backward_error(span: Span, id: radix_diagnostics::DiagnosticId) -> SemanticError {
    radix_annotation_error(span, id, "@ radix backward")
}

/// Preserve the strict syntax view's span, diagnostic ID, and annotation label in a semantic diagnostic.
fn invalid_annotation_error(error: InvalidAnnotationView) -> SemanticError {
    let id = match error.issue {
        "non_string_lane_value" => radix_diagnostics::DiagnosticId::NotStringLaneValue,
        "missing_directive" => radix_diagnostics::DiagnosticId::MissingDirective,
        "missing_type_param" => radix_diagnostics::DiagnosticId::MissingTypeParam,
        "non_identifier_type_param" => radix_diagnostics::DiagnosticId::NotIdentifierTypeParam,
        "empty_radix_typus_domain" => radix_diagnostics::DiagnosticId::SemanticEmptyRadixTypeDomain,
        "non_type_allowed" => radix_diagnostics::DiagnosticId::NotTypeAllowed,
        _ => {
            debug_assert!(
                false,
                "unregistered InvalidAnnotationView issue: {}",
                error.issue
            );
            radix_diagnostics::DiagnosticId::UnknownDirective
        }
    };
    radix_annotation_error(error.span, id, error.annotation)
}

/// Construct an unrendered `AnnotationInvalid` diagnostic with named catalog arguments.
///
/// The braced type-domain example is supplied uniformly for diagnostic rendering; this
/// helper neither formats localized prose nor emits the diagnostic itself.
fn radix_annotation_error(
    span: Span,
    id: radix_diagnostics::DiagnosticId,
    annotation: &'static str,
) -> SemanticError {
    SemanticError::from_id(id, SemanticErrorKind::AnnotationInvalid, span)
        .with_arg("annotation", annotation)
        .with_arg("radix_typus_braced", "@ faber { param = T, allowed = i32 }")
}

// ---------------------------------------------------------------------------
// Backward annotation parsing
// ---------------------------------------------------------------------------

/// Retain the first valid statement-form backward request and append all parser errors.
///
/// Later valid requests add `conflicting_backward` diagnostics, even for the same name.
/// Malformed requests do not clear an earlier valid result, so `Some` is not proof of an
/// error-free annotation set. `None` means no valid request was found, whether absent or
/// malformed. Returned records still carry `DefId::INVALID`; collection establishes identity
/// and checks the AIR pairing. Predeclaration reuses this parser without reporting errors.
pub(crate) fn collect_backward_from_annotations(
    annotations: &[&Annotation],
    interner: &Interner,
    errors: &mut Vec<SemanticError>,
) -> Option<RadixBackward> {
    let mut backward: Option<RadixBackward> = None;

    for annotation in annotations {
        match backward_from_annotation(annotation, interner) {
            BackwardParse::Parsed(parsed) => {
                if backward.is_some() {
                    errors.push(radix_backward_error(
                        annotation.span,
                        radix_diagnostics::DiagnosticId::ConflictingBackward,
                    ));
                } else {
                    backward = Some(parsed);
                }
            }
            BackwardParse::Error(error) => {
                errors.push(error);
            }
            BackwardParse::Skip => {}
        }
    }

    backward
}

/// Separate a backward request from errors and annotations assigned to other directive parsers.
enum BackwardParse {
    /// Valid request whose companion identity has not yet been allocated.
    Parsed(RadixBackward),
    /// Malformed request to report, unlike classification errors consumed as skips.
    Error(SemanticError),
    /// No statement-form backward request for this parser to collect.
    Skip,
}

/// Classify statement and braced carriers, treating other families/directives as non-error skips.
fn backward_from_annotation(annotation: &Annotation, interner: &Interner) -> BackwardParse {
    match &annotation.kind {
        AnnotationKind::Statement(stmt) => {
            radix_backward_statement(annotation.span, stmt, interner)
        }
        AnnotationKind::Braced(braced) => radix_backward_braced(annotation.span, braced, interner),
        _ => BackwardParse::Skip,
    }
}

/// Parse the braced carrier
/// `@ radix { backward = "name", wrt = ["a", "b"], forward_saved = "f", saves_type = "S" }`.
///
/// `backward` is a string field; the optional `wrt` field is a list of bare parameter-name
/// strings whose order is the companion's gradient-tuple order. The optional `forward_saved`
/// string names a paired forward-with-saves companion and the optional `saves_type` string
/// names its opaque saves bundle type. A braced `radix` annotation naming none of these is a
/// skip, so a lane-only record stays with the lane parser. `wrt` or `forward_saved` without
/// `backward` is a request missing its companion name; `saves_type` without `forward_saved`
/// names a type no companion produces, and a non-string `saves_type` is refused.
fn radix_backward_braced(
    annotation_span: Span,
    braced: &radix_syntax::BracedAnnotation,
    interner: &Interner,
) -> BackwardParse {
    if !braced
        .family
        .is_some_and(radix_syntax::AnnotationFamily::is_faber_or_radix)
    {
        return BackwardParse::Skip;
    }
    let field = |key: &str| {
        braced
            .fields
            .iter()
            .find(|field| field.key.is_none() && interner.resolve(field.name.name) == key)
    };
    let Some(backward_field) = field("backward") else {
        return if field("wrt").is_some() || field("forward_saved").is_some() {
            BackwardParse::Error(radix_backward_error(
                annotation_span,
                radix_diagnostics::DiagnosticId::MissingBackwardName,
            ))
        } else {
            BackwardParse::Skip
        };
    };
    let Some(companion_name) = string_field_symbol(&backward_field.value) else {
        return BackwardParse::Error(radix_backward_error(
            backward_field.span,
            radix_diagnostics::DiagnosticId::NotStringBackwardName,
        ));
    };
    let mut parsed = RadixBackward {
        companion_name,
        companion_def_id: DefId::INVALID,
        selected_params: None,
        forward_saved: None,
    };
    if let Some(forward_saved_field) = field("forward_saved") {
        match forward_saved_request(forward_saved_field, braced, interner) {
            Ok(forward_saved) => parsed.forward_saved = Some(forward_saved),
            Err(error) => return BackwardParse::Error(error),
        }
    } else if let Some(saves_type_field) = field("saves_type") {
        return BackwardParse::Error(radix_backward_error(
            saves_type_field.span,
            radix_diagnostics::DiagnosticId::BackwardSavesTypeWithoutForwardSaved,
        ));
    }
    let Some(wrt_field) = field("wrt") else {
        return BackwardParse::Parsed(parsed);
    };
    match wrt_param_names(wrt_field, interner) {
        Ok(names) => parsed.selected_params = Some(names),
        Err((span, id, name, value)) => {
            return BackwardParse::Error(radix_backward_error(span, id).with_arg(name, value));
        }
    }
    BackwardParse::Parsed(parsed)
}

/// Read the `forward_saved` field and its optional `saves_type` partner.
///
/// A present `forward_saved` must be a string field and refuses otherwise with the
/// backward-name diagnostic, as `backward` does. A `saves_type` must then be a string
/// naming the bundle type; anything else is `BackwardSavesTypeInvalidValue` with the
/// offending payload as `value`. Every identity is `DefId::INVALID` until collection
/// installs the predeclared ones.
fn forward_saved_request(
    forward_saved_field: &radix_syntax::AnnotationField,
    braced: &radix_syntax::BracedAnnotation,
    interner: &Interner,
) -> Result<RadixForwardSaved, SemanticError> {
    let Some(companion_name) = string_field_symbol(&forward_saved_field.value) else {
        return Err(radix_backward_error(
            forward_saved_field.span,
            radix_diagnostics::DiagnosticId::NotStringBackwardName,
        ));
    };
    let saves_type_field = braced
        .fields
        .iter()
        .find(|field| field.key.is_none() && interner.resolve(field.name.name) == "saves_type");
    let saves_type = match saves_type_field {
        None => None,
        Some(saves_type_field) => match string_field_symbol(&saves_type_field.value) {
            Some(name) => Some(name),
            None => {
                let (span, value) = match &saves_type_field.value {
                    radix_syntax::AnnotationFieldValue::Expr(expr) => (expr.span, "not a string"),
                    _ => (saves_type_field.span, "a type"),
                };
                return Err(radix_backward_error(
                    span,
                    radix_diagnostics::DiagnosticId::BackwardSavesTypeInvalidValue,
                )
                .with_arg("value", value.to_owned()));
            }
        },
    };
    Ok(RadixForwardSaved {
        companion_name,
        companion_def_id: DefId::INVALID,
        saves_def_id: DefId::INVALID,
        saves_type,
    })
}

/// The symbol of a string-literal expression field; any other payload is `None`.
fn string_field_symbol(value: &radix_syntax::AnnotationFieldValue) -> Option<radix_lexer::Symbol> {
    let radix_syntax::AnnotationFieldValue::Expr(expr) = value else {
        return None;
    };
    match &expr.kind {
        radix_syntax::ExprKind::Literal(radix_syntax::Literal::String(symbol)) => Some(*symbol),
        _ => None,
    }
}

/// Read a `wrt` field as distinct bare parameter names, in written order.
///
/// The payload must be an array literal of string literals. On failure the error carries the
/// offending span, the diagnostic identity, and its one named argument.
fn wrt_param_names(
    field: &radix_syntax::AnnotationField,
    interner: &Interner,
) -> Result<Vec<radix_lexer::Symbol>, (Span, radix_diagnostics::DiagnosticId, &'static str, String)>
{
    let invalid = |span: Span, value: &str| {
        (
            span,
            radix_diagnostics::DiagnosticId::BackwardWrtInvalidValue,
            "value",
            value.to_owned(),
        )
    };
    let radix_syntax::AnnotationFieldValue::Expr(expr) = &field.value else {
        return Err(invalid(field.span, "a type"));
    };
    let radix_syntax::ExprKind::Array(array) = &expr.kind else {
        return Err(invalid(expr.span, "not a list"));
    };
    let mut names: Vec<radix_lexer::Symbol> = Vec::with_capacity(array.elements.len());
    for element in &array.elements {
        let radix_syntax::ArrayElement::Expr { expr, .. } = element else {
            return Err(invalid(field.span, "a spread"));
        };
        let radix_syntax::ExprKind::Literal(radix_syntax::Literal::String(symbol)) = &expr.kind
        else {
            return Err(invalid(expr.span, "not a string"));
        };
        let text = interner.resolve(*symbol);
        // Dotted record paths are deferred; a dotted string names no parameter.
        if text.contains('.') {
            return Err(invalid(expr.span, text));
        }
        if names.contains(symbol) {
            return Err((
                expr.span,
                radix_diagnostics::DiagnosticId::BackwardWrtDuplicateParam,
                "param",
                text.to_owned(),
            ));
        }
        names.push(*symbol);
    }
    if names.is_empty() {
        return Err((
            expr.span,
            radix_diagnostics::DiagnosticId::BackwardWrtEmpty,
            "annotation",
            "@ radix backward".to_owned(),
        ));
    }
    Ok(names)
}

/// Reject a `wrt` name that no parameter of the primal declares.
fn reject_unknown_wrt_params(
    decl: &radix_syntax::FuncDecl,
    backward: &RadixBackward,
    stmt_span: Span,
    interner: &Interner,
    errors: &mut Vec<SemanticError>,
) {
    let Some(selected) = &backward.selected_params else {
        return;
    };
    for &name in selected {
        if !decl.params.iter().any(|param| param.name.name == name) {
            errors.push(
                radix_backward_error(
                    stmt_span,
                    radix_diagnostics::DiagnosticId::BackwardWrtUnknownParam,
                )
                .with_arg("param", interner.resolve(name)),
            );
        }
    }
}

/// Parse the `radix` family with exactly two argument tokens: `backward` and a string name.
///
/// Successful records request companion allocation and default to all tensor parameters.
/// No parameter-selection syntax is parsed here. Non-radix families and non-backward
/// directives are returned as `Skip`; missing directives, missing names, extra arguments,
/// and non-string names remain errors.
fn radix_backward_statement(
    annotation_span: Span,
    stmt: &radix_syntax::AnnotationStmt,
    interner: &Interner,
) -> BackwardParse {
    if !stmt
        .family
        .is_some_and(radix_syntax::AnnotationFamily::is_faber_or_radix)
    {
        return BackwardParse::Skip;
    }
    let Some(directive) = stmt.args.first() else {
        return BackwardParse::Error(radix_backward_error(
            annotation_span,
            radix_diagnostics::DiagnosticId::MissingDirective,
        ));
    };
    let TokenKind::Ident(symbol) = directive.kind else {
        return BackwardParse::Skip;
    };
    if interner.resolve(symbol) != "backward" {
        return BackwardParse::Skip;
    }
    let Some(value) = stmt.args.get(1) else {
        return BackwardParse::Error(radix_backward_error(
            annotation_span,
            radix_diagnostics::DiagnosticId::MissingBackwardName,
        ));
    };
    if stmt.args.len() > 2 {
        return BackwardParse::Error(radix_backward_error(
            value.span,
            radix_diagnostics::DiagnosticId::ExtraBackwardArgs,
        ));
    }
    match value.kind {
        TokenKind::String(name) => BackwardParse::Parsed(RadixBackward {
            companion_name: name,
            companion_def_id: DefId::INVALID,
            selected_params: None,
            forward_saved: None,
        }),
        _ => BackwardParse::Error(radix_backward_error(
            value.span,
            radix_diagnostics::DiagnosticId::NotStringBackwardName,
        )),
    }
}

/// Append placement errors for parsed backward requests and malformed forms claimed by its parser.
///
/// The parser's missing-directive case also counts as a match; other directive names do not.
/// Diagnostics stay in the caller's vector rather than being emitted here.
fn reject_unsupported_radix_backward_annotations(
    annotations: &[Annotation],
    interner: &Interner,
    placement: &str,
    errors: &mut Vec<SemanticError>,
) {
    for annotation in annotations {
        if is_radix_backward_annotation(annotation, interner) {
            errors.push(
                radix_backward_error(
                    annotation.span,
                    radix_diagnostics::DiagnosticId::UnsupportedPlacement,
                )
                .with_arg("placement", placement),
            );
        }
    }
}

/// Whether the backward parser claims this annotation, including malformed radix statements.
///
/// `false` includes other directives, other families, and non-statement/braced carriers.
fn is_radix_backward_annotation(annotation: &Annotation, interner: &Interner) -> bool {
    matches!(
        backward_from_annotation(annotation, interner),
        BackwardParse::Parsed(_) | BackwardParse::Error(_)
    )
}

// ---------------------------------------------------------------------------
// General radix directive validation
// ---------------------------------------------------------------------------

/// Reject unknown identifier directives in statement-form `@ radix` annotations.
///
/// `lane`, `backward`, and `contract` are recognized; their arguments are checked by
/// their owning parsers. Missing/non-identifier directives and all braced carriers are
/// left to other checks. This function validates names, not the whole annotation namespace.
fn validate_radix_directives_for_annotations(
    annotations: &[&Annotation],
    interner: &Interner,
    errors: &mut Vec<SemanticError>,
) {
    for annotation in annotations {
        let AnnotationKind::Statement(stmt) = &annotation.kind else {
            continue;
        };
        if !stmt
            .family
            .is_some_and(radix_syntax::AnnotationFamily::is_faber_or_radix)
        {
            continue;
        }
        let Some(directive) = stmt.args.first() else {
            continue;
        };
        let TokenKind::Ident(symbol) = directive.kind else {
            continue;
        };
        let directive_str = interner.resolve(symbol);
        // `contract` is validated by `radix_contract::validate_declaration`.
        if matches!(directive_str, "lane" | "backward" | "contract") {
            continue;
        }
        errors.push(radix_annotation_error(
            directive.span,
            radix_diagnostics::DiagnosticId::UnknownDirective,
            "@ radix",
        ));
    }
}
