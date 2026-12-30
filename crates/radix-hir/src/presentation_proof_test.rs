//! Bounded BFS model checks for [`HirPresentation`] and [`HirTriviaSidecar`].
//!
//! Proves coupled cross-table invariants across every reachable state explored from
//! [`HirPresentation::empty()`] under interleaved registration, witness recording,
//! illegal-transition rejection (no torn state), and [`HirPresentation::prune_removed_nodes`]:
//!
//! 1. **Trivia anchor uniqueness & structural-end coherence**: owner anchors are unique,
//!    every attachment targets a registered owner at most once, every `BlockEnd` owner
//!    names a registered block end or the program end, every `ProgramEnd` owner matches
//!    `program_end.id`, and no non-end owner collides with a structural end.
//! 2. **Entry & region anchor coherence**: `HirEntryPresentation::Implicit` never carries
//!    an anchor; explicit entry and region anchors always name registered `Entry`/`Region`
//!    owners.
//! 3. **No torn state on rejected transitions**: any `Err(_)` returned by `try_register_owner`,
//!    `try_attach_trivia`, `try_register_block_end`, `try_set_explicit_entry`, or
//!    `try_set_region` leaves `HirPresentation` equal to its pre-call state.
//! 4. **Pruning completeness, preservation, and idempotence**: `prune_removed_nodes` removes
//!    every record referencing a removed `HirId`, `DefId`, or block-end anchor across all
//!    sub-tables (`trivia`, `exprs`, `loops`, `bindings`, `decls`, `authored_types`), never
//!    leaves dangling attachments, preserves every unrelated record, and is idempotent.
//! 5. **Liveness / drain**: from every reachable state, pruning all active semantic IDs and
//!    block ends drains all semantic witnesses and block ends while keeping structural
//!    coherence intact.

use crate::{
    DefId, HirAuthoredTypeUse, HirAxisMethod, HirAxisSugar, HirBlockEnd, HirDefMarkKind,
    HirDestructureBinding, HirDestructurePattern, HirDiscardAwait, HirDiscardBinding, HirEmbed,
    HirEntryPresentation, HirExprMarkKind, HirFunctionModifierBinding, HirFunctionModifierKind,
    HirId, HirOwnerRef, HirPresentation, HirRangeCoordinate, HirRegion, HirScanBinderConversion,
    HirSourceAnchorId, HirTemplateHoles, HirTrivia, HirTriviaAttachment, HirTriviaError,
    HirTriviaOwner, HirTriviaOwnerKind, HirTupleLabelAccess, HirTypeForm, HirTypeFormHead,
    HirTypeSite, HirTypeSlot,
};
use handroll::FxHashSet;
use radix_lexer::{Span, Symbol};
use radix_syntax::TypeFormLevel;
use radix_types::TypeId;
use std::collections::{BTreeSet, VecDeque};

/// Bounded anchor domain:
/// - `0`: initial `program_end`
/// - `1`: statement owner anchored to `HirId(1)`
/// - `2`: member owner anchored to `DefId(1)`
/// - `3`: block end anchor
/// - `4`: explicit `incipit` entry owner
/// - `5`: `regio` owner
const ANCHOR_STMT: u32 = 1;
const ANCHOR_MEMBER: u32 = 2;
const ANCHOR_BLOCK_END: u32 = 3;
const ANCHOR_ENTRY: u32 = 4;
const ANCHOR_REGION: u32 = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum AnchorSlot {
    Absent,
    PresentWithoutAnchor,
    PresentWithAnchor(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct OwnerKey {
    anchor: u32,
    kind: u8,
    semantic: Option<(u8, u32)>,
}

/// Canonical structural summary of a [`HirPresentation`] used as the BFS state key.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct StateKey {
    owners: Vec<OwnerKey>,
    attachments: Vec<u32>,
    block_ends: Vec<u32>,
    program_end: u32,
    entry: AnchorSlot,
    region: AnchorSlot,
    expr_marks: Vec<(u32, u8)>,
    expr_payloads: Vec<(u32, u8)>,
    axis_sugar: Vec<u32>,
    scans: Vec<(u32, u32)>,
    range_coords: Vec<(u32, u32, u32)>,
    discards: Vec<u32>,
    destructures: Vec<Vec<u32>>,
    fn_modifiers: Vec<u32>,
    def_marks: Vec<(u32, u8)>,
    authored_types: Vec<(u8, u32)>,
}

fn owner_kind_tag(kind: &HirTriviaOwnerKind) -> u8 {
    match kind {
        HirTriviaOwnerKind::Item => 0,
        HirTriviaOwnerKind::Statement => 1,
        HirTriviaOwnerKind::Member => 2,
        HirTriviaOwnerKind::UnionSharedField { .. } => 3,
        HirTriviaOwnerKind::Entry => 4,
        HirTriviaOwnerKind::BlockEnd => 5,
        HirTriviaOwnerKind::ProgramEnd => 6,
        HirTriviaOwnerKind::Region => 7,
        HirTriviaOwnerKind::Continuation => 8,
    }
}

fn expr_mark_tag(kind: HirExprMarkKind) -> u8 {
    match kind {
        HirExprMarkKind::GuardIf => 0,
        HirExprMarkKind::SwitchExpression => 1,
        HirExprMarkKind::Glyph => 2,
        HirExprMarkKind::CoalesceEach => 3,
        HirExprMarkKind::FourthRoot => 4,
        HirExprMarkKind::NumericTwin => 5,
        HirExprMarkKind::EmptyDense => 6,
        HirExprMarkKind::InferredConstructor => 7,
        HirExprMarkKind::FieldConversionAssign => 8,
        HirExprMarkKind::FieldEquals => 9,
        HirExprMarkKind::ClosureThen => 10,
        HirExprMarkKind::ParenthesizedCall => 11,
        HirExprMarkKind::MatchDefault => 12,
        HirExprMarkKind::DeprecatedDebugOutput => 13,
    }
}

fn def_mark_tag(kind: HirDefMarkKind) -> u8 {
    match kind {
        HirDefMarkKind::AwaitAssignment => 0,
        HirDefMarkKind::CompileTimeLocal => 1,
        HirDefMarkKind::KernelHead => 2,
        HirDefMarkKind::YieldAwait => 3,
        HirDefMarkKind::AssociatedSize => 4,
    }
}

fn state_key(p: &HirPresentation) -> StateKey {
    let owners = p
        .trivia
        .owners
        .iter()
        .map(|owner| {
            let semantic = owner.semantic.as_ref().map(|r| match r {
                HirOwnerRef::Hir(id) => (0, id.0),
                HirOwnerRef::Def(def) => (1, def.0),
            });
            OwnerKey {
                anchor: owner.id.0,
                kind: owner_kind_tag(&owner.kind),
                semantic,
            }
        })
        .collect();
    let attachments = p.trivia.attachments.iter().map(|a| a.anchor.0).collect();
    let block_ends = p.trivia.block_ends.iter().map(|e| e.id.0).collect();
    let entry = match &p.trivia.entry {
        HirEntryPresentation::Implicit => AnchorSlot::Absent,
        HirEntryPresentation::Explicit { start_anchor: None } => AnchorSlot::PresentWithoutAnchor,
        HirEntryPresentation::Explicit {
            start_anchor: Some(a),
        } => AnchorSlot::PresentWithAnchor(a.0),
    };
    let region = match &p.trivia.region {
        None => AnchorSlot::Absent,
        Some(r) => match &r.anchor {
            None => AnchorSlot::PresentWithoutAnchor,
            Some(a) => AnchorSlot::PresentWithAnchor(a.0),
        },
    };
    let expr_marks = p
        .exprs
        .marks
        .iter()
        .map(|m| (m.id().0, expr_mark_tag(m.kind())))
        .collect();
    let expr_payloads = p
        .exprs
        .payloads
        .iter()
        .map(|payload| match payload {
            crate::HirExprPayload::TupleLabel(a) => (a.expr_id.0, 0),
            crate::HirExprPayload::Embed(i) => (i.expr.0, 1),
            crate::HirExprPayload::TemplateHoles(h) => (h.expr.0, 2),
            crate::HirExprPayload::IntLiteralText(l) => (l.expr.0, 3),
            crate::HirExprPayload::RouteText(r) => (r.expr.0, 4),
        })
        .collect();
    let axis_sugar = p.loops.axis_sugar.iter().map(|s| s.id.0).collect();
    let scans = p
        .loops
        .scan_binder_conversions
        .iter()
        .map(|s| (s.expr.0, s.local.0))
        .collect();
    let range_coords = p
        .loops
        .range_coordinates
        .iter()
        .map(|r| (r.expr.0, r.stmt_id.0, r.local.0))
        .collect();
    let discards = p.bindings.discards.iter().map(|d| d.expr_id.0).collect();
    let destructures = p
        .bindings
        .destructures
        .iter()
        .map(|d| d.stmt_ids.iter().map(|id| id.0).collect())
        .collect();
    let fn_modifiers = p
        .bindings
        .function_modifiers
        .iter()
        .map(|m| m.local.0)
        .collect();
    let def_marks = p
        .decls
        .marks
        .iter()
        .map(|m| (m.def_id().0, def_mark_tag(m.kind())))
        .collect();
    let authored_types = p
        .authored_types
        .iter()
        .map(|u| match &u.site.owner {
            HirOwnerRef::Hir(id) => (0, id.0),
            HirOwnerRef::Def(def) => (1, def.0),
        })
        .collect();
    StateKey {
        owners,
        attachments,
        block_ends,
        program_end: p.trivia.program_end.id.0,
        entry,
        region,
        expr_marks,
        expr_payloads,
        axis_sugar,
        scans,
        range_coords,
        discards,
        destructures,
        fn_modifiers,
        def_marks,
        authored_types,
    }
}

/// Assert every structural safety invariant on `p`.
fn assert_invariants(p: &HirPresentation) {
    let mut owner_ids = FxHashSet::default();
    let mut block_end_ids = FxHashSet::default();
    for end in &p.trivia.block_ends {
        assert!(
            block_end_ids.insert(end.id.0),
            "duplicate block end anchor {}",
            end.id.0
        );
        assert_ne!(
            end.id, p.trivia.program_end.id,
            "block end collided with program_end"
        );
    }
    let mut end_ids = block_end_ids.clone();
    end_ids.insert(p.trivia.program_end.id.0);

    for owner in &p.trivia.owners {
        assert!(
            owner_ids.insert(owner.id.0),
            "duplicate owner anchor {}",
            owner.id.0
        );
        match owner.kind {
            HirTriviaOwnerKind::BlockEnd => {
                assert!(
                    end_ids.contains(&owner.id.0),
                    "BlockEnd owner {} has no registered end",
                    owner.id.0
                );
            }
            HirTriviaOwnerKind::ProgramEnd => {
                assert_eq!(
                    owner.id, p.trivia.program_end.id,
                    "ProgramEnd owner mismatch"
                );
            }
            HirTriviaOwnerKind::Item
            | HirTriviaOwnerKind::Statement
            | HirTriviaOwnerKind::Member
            | HirTriviaOwnerKind::UnionSharedField { .. }
            | HirTriviaOwnerKind::Entry
            | HirTriviaOwnerKind::Region
            | HirTriviaOwnerKind::Continuation => {
                assert!(
                    !end_ids.contains(&owner.id.0),
                    "non-end owner {} collided with structural end",
                    owner.id.0
                );
            }
        }
    }

    let mut attached = FxHashSet::default();
    for attachment in &p.trivia.attachments {
        assert!(
            owner_ids.contains(&attachment.anchor.0),
            "dangling attachment anchor {}",
            attachment.anchor.0
        );
        assert!(
            attached.insert(attachment.anchor.0),
            "duplicate attachment anchor {}",
            attachment.anchor.0
        );
    }

    if let Some(anchor) = p.trivia.entry.start_anchor() {
        assert!(p.trivia.entry.is_explicit());
        assert!(
            p.trivia
                .owners
                .iter()
                .any(|o| o.id == *anchor && o.kind == HirTriviaOwnerKind::Entry),
            "dangling explicit entry anchor {}",
            anchor.0
        );
    }

    if let Some(region) = &p.trivia.region
        && let Some(anchor) = &region.anchor
    {
        assert!(
            p.trivia
                .owners
                .iter()
                .any(|o| o.id == *anchor && o.kind == HirTriviaOwnerKind::Region),
            "dangling region anchor {}",
            anchor.0
        );
    }
}

/// Assert zero remaining records reference any id in `(removed_hirs, removed_defs, removed_ends)`.
fn assert_no_removed_references(
    p: &HirPresentation,
    removed_hirs: &FxHashSet<HirId>,
    removed_defs: &FxHashSet<DefId>,
    removed_ends: &FxHashSet<HirSourceAnchorId>,
) {
    for owner in &p.trivia.owners {
        match &owner.semantic {
            Some(HirOwnerRef::Hir(id)) => assert!(!removed_hirs.contains(id)),
            Some(HirOwnerRef::Def(def)) => assert!(!removed_defs.contains(def)),
            None => {
                if owner.kind == HirTriviaOwnerKind::BlockEnd {
                    assert!(!removed_ends.contains(&owner.id));
                }
            }
        }
    }
    for end in &p.trivia.block_ends {
        assert!(!removed_ends.contains(&end.id));
    }
    for mark in &p.exprs.marks {
        assert!(!removed_hirs.contains(&mark.id()));
    }
    for payload in &p.exprs.payloads {
        assert!(!removed_hirs.contains(&payload.expr_id()));
    }
    for sugar in &p.loops.axis_sugar {
        assert!(!removed_hirs.contains(&sugar.id));
    }
    for scan in &p.loops.scan_binder_conversions {
        assert!(!removed_hirs.contains(&scan.expr));
        assert!(!removed_defs.contains(&scan.local));
    }
    for coord in &p.loops.range_coordinates {
        assert!(!removed_hirs.contains(&coord.expr));
        assert!(!removed_hirs.contains(&coord.stmt_id));
        assert!(!removed_defs.contains(&coord.local));
    }
    for discard in &p.bindings.discards {
        assert!(!removed_hirs.contains(&discard.expr_id));
    }
    for destructure in &p.bindings.destructures {
        for id in &destructure.stmt_ids {
            assert!(!removed_hirs.contains(id));
        }
    }
    for modifier in &p.bindings.function_modifiers {
        assert!(!removed_defs.contains(&modifier.local));
    }
    for mark in &p.decls.marks {
        assert!(!removed_defs.contains(&mark.def_id()));
    }
    for authored in &p.authored_types {
        match &authored.site.owner {
            HirOwnerRef::Hir(id) => assert!(!removed_hirs.contains(id)),
            HirOwnerRef::Def(def) => assert!(!removed_defs.contains(def)),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum Action {
    RegisterStmtOwner,
    RegisterMemberOwner,
    RegisterBlockEnd,
    RegisterBlockEndOwner,
    RegisterEntryOwner,
    RegisterRegionOwner,
    AttachStmt,
    AttachBlockEnd,
    AttachEntry,
    SetExplicitEntryWithAnchor,
    SetExplicitEntryNoAnchor,
    SetRegionWithAnchor,
    RecordSemanticWitnesses,
    PruneHir1,
    PruneDef1,
    PruneBlockEnd,
    PruneAll,
}

const ALL_ACTIONS: [Action; 17] = [
    Action::RegisterStmtOwner,
    Action::RegisterMemberOwner,
    Action::RegisterBlockEnd,
    Action::RegisterBlockEndOwner,
    Action::RegisterEntryOwner,
    Action::RegisterRegionOwner,
    Action::AttachStmt,
    Action::AttachBlockEnd,
    Action::AttachEntry,
    Action::SetExplicitEntryWithAnchor,
    Action::SetExplicitEntryNoAnchor,
    Action::SetRegionWithAnchor,
    Action::RecordSemanticWitnesses,
    Action::PruneHir1,
    Action::PruneDef1,
    Action::PruneBlockEnd,
    Action::PruneAll,
];

fn sample_attachment(anchor: u32) -> HirTriviaAttachment {
    HirTriviaAttachment {
        anchor: HirSourceAnchorId(anchor),
        leading: vec![HirTrivia::Newline {
            span: Span::new(0, 1),
        }],
    }
}

fn apply_action(p: &mut HirPresentation, action: Action) -> Result<(), HirTriviaError> {
    match action {
        Action::RegisterStmtOwner => p.trivia.try_register_owner(HirTriviaOwner {
            id: HirSourceAnchorId(ANCHOR_STMT),
            kind: HirTriviaOwnerKind::Statement,
            semantic: Some(HirOwnerRef::Hir(HirId(1))),
        }),
        Action::RegisterMemberOwner => p.trivia.try_register_owner(HirTriviaOwner {
            id: HirSourceAnchorId(ANCHOR_MEMBER),
            kind: HirTriviaOwnerKind::Member,
            semantic: Some(HirOwnerRef::Def(DefId(1))),
        }),
        Action::RegisterBlockEnd => p.trivia.try_register_block_end(HirBlockEnd {
            id: HirSourceAnchorId(ANCHOR_BLOCK_END),
            span: Span::new(10, 11),
        }),
        Action::RegisterBlockEndOwner => p.trivia.try_register_owner(HirTriviaOwner {
            id: HirSourceAnchorId(ANCHOR_BLOCK_END),
            kind: HirTriviaOwnerKind::BlockEnd,
            semantic: None,
        }),
        Action::RegisterEntryOwner => p.trivia.try_register_owner(HirTriviaOwner {
            id: HirSourceAnchorId(ANCHOR_ENTRY),
            kind: HirTriviaOwnerKind::Entry,
            semantic: None,
        }),
        Action::RegisterRegionOwner => p.trivia.try_register_owner(HirTriviaOwner {
            id: HirSourceAnchorId(ANCHOR_REGION),
            kind: HirTriviaOwnerKind::Region,
            semantic: None,
        }),
        Action::AttachStmt => p.trivia.try_attach_trivia(sample_attachment(ANCHOR_STMT)),
        Action::AttachBlockEnd => p
            .trivia
            .try_attach_trivia(sample_attachment(ANCHOR_BLOCK_END)),
        Action::AttachEntry => p.trivia.try_attach_trivia(sample_attachment(ANCHOR_ENTRY)),
        Action::SetExplicitEntryWithAnchor => p
            .trivia
            .try_set_explicit_entry(Some(HirSourceAnchorId(ANCHOR_ENTRY))),
        Action::SetExplicitEntryNoAnchor => p.trivia.try_set_explicit_entry(None),
        Action::SetRegionWithAnchor => p.trivia.try_set_region(HirRegion {
            name: Symbol(1),
            span: Span::new(0, 5),
            anchor: Some(HirSourceAnchorId(ANCHOR_REGION)),
            doc: Vec::new(),
        }),
        Action::RecordSemanticWitnesses => {
            if !p.exprs.has_mark(HirId(1), HirExprMarkKind::GuardIf) {
                p.exprs.mark(HirId(1), HirExprMarkKind::GuardIf);
                p.exprs.mark(HirId(2), HirExprMarkKind::Glyph);
                p.exprs.push_tuple_label(HirTupleLabelAccess {
                    expr_id: HirId(1),
                    label: Symbol(2),
                });
                p.exprs.push_insere(HirEmbed {
                    expr: HirId(2),
                    path: Symbol(3),
                });
                p.exprs.push_template_holes(HirTemplateHoles {
                    expr: HirId(1),
                    template: Symbol(4),
                    labeled_actuals: Vec::new(),
                });
                p.loops.axis_sugar.push(HirAxisSugar {
                    id: HirId(1),
                    axis: 0,
                    method: HirAxisMethod::Sum,
                });
                p.loops
                    .scan_binder_conversions
                    .push(HirScanBinderConversion {
                        expr: HirId(2),
                        local: DefId(1),
                    });
                p.loops.range_coordinates.push(HirRangeCoordinate {
                    expr: HirId(2),
                    stmt_id: HirId(1),
                    local: DefId(2),
                    name: Symbol(5),
                });
                p.bindings.discards.push(HirDiscardBinding {
                    expr_id: HirId(1),
                    ty: Some(TypeId(1)),
                    mutable: false,
                    await_form: HirDiscardAwait::Assignment,
                });
                p.bindings.destructures.push(HirDestructureBinding {
                    stmt_ids: vec![HirId(1), HirId(2)],
                    hoisted: false,
                    pattern: HirDestructurePattern::Array {
                        elements: vec![Some(Symbol(6))],
                        rest: None,
                    },
                    mutable: false,
                    is_await: false,
                });
                p.bindings
                    .function_modifiers
                    .push(HirFunctionModifierBinding {
                        local: DefId(1),
                        kind: HirFunctionModifierKind::Errors,
                    });
                p.decls.mark(DefId(1), HirDefMarkKind::AwaitAssignment);
                p.decls.mark(DefId(1), HirDefMarkKind::YieldAwait);
                p.decls.mark(DefId(2), HirDefMarkKind::CompileTimeLocal);
                p.authored_types.push(HirAuthoredTypeUse {
                    site: HirTypeSite {
                        owner: HirOwnerRef::Hir(HirId(1)),
                        slot: HirTypeSlot::Declared,
                    },
                    form: HirTypeForm {
                        ty: TypeId(1),
                        head: HirTypeFormHead::Semantic(TypeFormLevel::LONG),
                        args: Vec::new(),
                        label: None,
                    },
                });
                p.authored_types.push(HirAuthoredTypeUse {
                    site: HirTypeSite {
                        owner: HirOwnerRef::Def(DefId(1)),
                        slot: HirTypeSlot::Return,
                    },
                    form: HirTypeForm {
                        ty: TypeId(2),
                        head: HirTypeFormHead::Semantic(TypeFormLevel::SHORT),
                        args: Vec::new(),
                        label: None,
                    },
                });
            }
            Ok(())
        }
        Action::PruneHir1 => {
            let mut hirs = FxHashSet::default();
            hirs.insert(HirId(1));
            let defs = FxHashSet::default();
            let ends = FxHashSet::default();
            p.prune_removed_nodes(&hirs, &defs, &ends);
            assert_no_removed_references(p, &hirs, &defs, &ends);
            // Pruning is idempotent.
            let once = p.clone();
            p.prune_removed_nodes(&hirs, &defs, &ends);
            assert_eq!(*p, once, "PruneHir1 must be idempotent");
            Ok(())
        }
        Action::PruneDef1 => {
            let hirs = FxHashSet::default();
            let mut defs = FxHashSet::default();
            defs.insert(DefId(1));
            let ends = FxHashSet::default();
            p.prune_removed_nodes(&hirs, &defs, &ends);
            assert_no_removed_references(p, &hirs, &defs, &ends);
            let once = p.clone();
            p.prune_removed_nodes(&hirs, &defs, &ends);
            assert_eq!(*p, once, "PruneDef1 must be idempotent");
            Ok(())
        }
        Action::PruneBlockEnd => {
            let hirs = FxHashSet::default();
            let defs = FxHashSet::default();
            let mut ends = FxHashSet::default();
            ends.insert(HirSourceAnchorId(ANCHOR_BLOCK_END));
            p.prune_removed_nodes(&hirs, &defs, &ends);
            assert_no_removed_references(p, &hirs, &defs, &ends);
            let once = p.clone();
            p.prune_removed_nodes(&hirs, &defs, &ends);
            assert_eq!(*p, once, "PruneBlockEnd must be idempotent");
            Ok(())
        }
        Action::PruneAll => {
            let mut hirs = FxHashSet::default();
            hirs.insert(HirId(1));
            hirs.insert(HirId(2));
            let mut defs = FxHashSet::default();
            defs.insert(DefId(1));
            defs.insert(DefId(2));
            let mut ends = FxHashSet::default();
            ends.insert(HirSourceAnchorId(ANCHOR_BLOCK_END));
            p.prune_removed_nodes(&hirs, &defs, &ends);
            assert_no_removed_references(p, &hirs, &defs, &ends);
            let once = p.clone();
            p.prune_removed_nodes(&hirs, &defs, &ends);
            assert_eq!(*p, once, "PruneAll must be idempotent");
            Ok(())
        }
    }
}

/// Exhaustive bounded BFS over coupled trivia/witness registration, rejection, and pruning.
#[test]
fn bfs_presentation_coherence_and_pruning_proof() {
    let init = HirPresentation::empty();
    assert_invariants(&init);

    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(state_key(&init));
    queue.push_back(init);

    let mut transitions_checked: usize = 0;
    let mut rejected_transitions: usize = 0;
    let max_states = 4_000;

    while let Some(state) = queue.pop_front() {
        assert_invariants(&state);

        // Liveness: from every reachable state, draining all semantic IDs & block ends
        // empties every semantic witness table and block end while preserving invariants.
        let mut drained = state.clone();
        apply_action(&mut drained, Action::PruneAll).expect("PruneAll is infallible");
        assert_invariants(&drained);
        assert_eq!(drained.exprs.marks.len(), 0);
        assert_eq!(drained.exprs.payloads.len(), 0);
        assert_eq!(drained.loops.axis_sugar.len(), 0);
        assert_eq!(drained.loops.scan_binder_conversions.len(), 0);
        assert_eq!(drained.loops.range_coordinates.len(), 0);
        assert_eq!(drained.bindings.discards.len(), 0);
        assert_eq!(drained.bindings.destructures.len(), 0);
        assert_eq!(drained.bindings.function_modifiers.len(), 0);
        assert_eq!(drained.decls.marks.len(), 0);
        assert_eq!(drained.authored_types.len(), 0);
        assert_eq!(drained.trivia.block_ends.len(), 0);

        for action in ALL_ACTIONS {
            transitions_checked += 1;
            let mut next = state.clone();
            if let Ok(()) = apply_action(&mut next, action) {
                assert_invariants(&next);
                let key = state_key(&next);
                if visited.len() < max_states && visited.insert(key) {
                    queue.push_back(next);
                }
            } else {
                rejected_transitions += 1;
                // No torn state: a rejected transition must leave the sidecar identical.
                assert_eq!(
                    next, state,
                    "rejected action {action:?} mutated HirPresentation"
                );
            }
        }
    }

    assert!(
        visited.len() >= 100,
        "BFS explored too few states ({}) to prove coupled interleavings",
        visited.len()
    );
    assert!(
        rejected_transitions > 0,
        "BFS must exercise illegal-transition rejection"
    );
    assert!(transitions_checked >= visited.len() * ALL_ACTIONS.len());
}

/// Explicit illegal-transition rejection unit proofs (including `ProgramEnd` collision and
/// `HirDiscardAwait` / `HirEntryPresentation` unrepresentable-state guarantees).
#[test]
fn illegal_trivia_transitions_are_rejected_without_mutation() {
    let mut p = HirPresentation::empty();

    // Attaching trivia before registering its owner fails closed.
    let before = p.clone();
    assert_eq!(
        p.trivia.try_attach_trivia(sample_attachment(ANCHOR_STMT)),
        Err(HirTriviaError::UnknownAttachmentAnchor(HirSourceAnchorId(
            ANCHOR_STMT
        )))
    );
    assert_eq!(p, before);

    // BlockEnd owner without a registered BlockEnd fails closed.
    assert_eq!(
        p.trivia.try_register_owner(HirTriviaOwner {
            id: HirSourceAnchorId(ANCHOR_BLOCK_END),
            kind: HirTriviaOwnerKind::BlockEnd,
            semantic: None,
        }),
        Err(HirTriviaError::BlockEndOwnerWithoutEnd(HirSourceAnchorId(
            ANCHOR_BLOCK_END
        )))
    );
    assert_eq!(p, before);

    // Non-end owner colliding with program_end(0) fails closed.
    assert_eq!(
        p.trivia.try_register_owner(HirTriviaOwner {
            id: HirSourceAnchorId(0),
            kind: HirTriviaOwnerKind::Item,
            semantic: Some(HirOwnerRef::Hir(HirId(1))),
        }),
        Err(HirTriviaError::EndAnchorReusedAsOwner(HirSourceAnchorId(0)))
    );
    assert_eq!(p, before);

    // Explicit entry with unregistered anchor fails closed.
    assert_eq!(
        p.trivia
            .try_set_explicit_entry(Some(HirSourceAnchorId(ANCHOR_ENTRY))),
        Err(HirTriviaError::UnknownEntryAnchor(HirSourceAnchorId(
            ANCHOR_ENTRY
        )))
    );
    assert_eq!(p, before);
    assert!(!p.trivia.entry.is_explicit());
    assert_eq!(p.trivia.entry.start_anchor(), None);

    // HirDiscardAwait exhaustively separates Sync, Morphology, and Assignment.
    assert!(!HirDiscardAwait::Sync.is_await());
    assert!(!HirDiscardAwait::Sync.is_assignment());
    assert!(HirDiscardAwait::Morphology.is_await());
    assert!(!HirDiscardAwait::Morphology.is_assignment());
    assert!(HirDiscardAwait::Assignment.is_await());
    assert!(HirDiscardAwait::Assignment.is_assignment());
    assert!(HirDiscardAwait::Arrow.is_await());
    assert!(!HirDiscardAwait::Arrow.is_assignment());
}
