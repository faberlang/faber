//! Reduction-prelude, converted-binder, presentation, and kernel-eligibility
//! validators extracted from `validate.rs` (file-size split, 2026-12-27).

use super::*;
/// There is exactly one witness for every nonempty-prelude `Reduction` and none for an empty
/// prelude. A witness owner must name a reduction that occurs once; each listed statement must
/// be that reduction's prelude `Local`, occur once, and appear in stored order. Only ids named by
/// a witness are required to be unique, so unrelated duplicate ids elsewhere are not rejected.
/// Nonempty preludes must carry an authored binder, a term body, a distinct raw-element binder,
/// initialized local statements, and a final local that defines the authored binder.
pub(super) fn validate_reduction_preludes(
    artifact: &HirArtifact,
    presentation: &radix_hir::HirPresentation,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    use radix_hir::visit::HirVisitor;

    let mut inventory = ReductionWitnessInventory::default();
    inventory.visit_program(&artifact.hir);
    for hook in &presentation.test_hooks {
        inventory.visit_block(&hook.body);
    }

    let invalid =
        |issue: &'static str, anchor: u32| HirArtifactError::InvalidPresentation { issue, anchor };
    let mut witnessed = FxHashSet::default();
    for witness in &presentation.reduction_preludes {
        checks.check_hir(witness.reduction)?;
        let mut occurrences = inventory.reductions_named(witness.reduction);
        let Some(facts) = occurrences.next() else {
            return Err(invalid(
                "reduction_prelude_witness_owner_not_reduction",
                witness.reduction.0,
            ));
        };
        // A repeated owner id is ambiguous even when every occurrence has a nonempty prelude.
        if occurrences.next().is_some() {
            return Err(invalid(
                "reduction_prelude_witness_owner_collision",
                witness.reduction.0,
            ));
        }
        if facts.prelude.is_empty() {
            return Err(invalid(
                "reduction_prelude_witness_empty_prelude",
                witness.reduction.0,
            ));
        }
        if !witnessed.insert(witness.reduction) {
            return Err(invalid(
                "duplicate_reduction_prelude_witness",
                witness.reduction.0,
            ));
        }
        if inventory.occurrences.get(&witness.reduction).copied() != Some(1) {
            return Err(invalid(
                "reduction_prelude_witness_owner_collision",
                witness.reduction.0,
            ));
        }
        let expected: Vec<_> = facts.prelude.iter().map(|stmt| stmt.id).collect();
        let mut locals = FxHashSet::default();
        for id in &witness.locals {
            checks.check_hir(*id)?;
            if !locals.insert(*id) {
                return Err(invalid("duplicate_reduction_prelude_local", id.0));
            }
            if inventory.occurrences.get(id).copied() != Some(1) {
                return Err(invalid("reduction_prelude_local_collision", id.0));
            }
        }
        if witness.locals != expected {
            return Err(invalid(
                "reduction_prelude_witness_mismatch",
                witness.reduction.0,
            ));
        }
    }

    for (reduction, facts) in &inventory.reductions {
        if facts.prelude.is_empty() {
            continue;
        }
        if !witnessed.contains(reduction) {
            return Err(invalid("missing_reduction_prelude_witness", reduction.0));
        }
        if facts.binding.is_none() || !facts.has_body {
            return Err(invalid("reduction_prelude_requires_term", reduction.0));
        }
        let mut authored_binders = Vec::with_capacity(1 + facts.lockstep.len());
        if let Some(primary) = facts.binding {
            authored_binders.push(primary);
        }
        authored_binders.extend(facts.lockstep.iter().map(|(def_id, _)| *def_id));

        let mut converted_slots = Vec::new();
        if let (Some(primary), Some(raw)) = (facts.binding, facts.raw_binding) {
            converted_slots.push((primary, raw));
        }
        for &(extra_def, extra_raw) in &facts.lockstep {
            if let Some(raw) = extra_raw {
                converted_slots.push((extra_def, raw));
            }
        }
        if converted_slots.is_empty() {
            return Err(invalid(
                "reduction_prelude_requires_raw_binding",
                reduction.0,
            ));
        }
        let mut seen_raws = FxHashSet::default();
        for &(_, raw) in &converted_slots {
            if authored_binders.contains(&raw) || !seen_raws.insert(raw) {
                return Err(invalid(
                    "reduction_prelude_raw_binding_aliases_authored",
                    reduction.0,
                ));
            }
        }
        let mut next_slot = 0usize;
        for stmt in &facts.prelude {
            let Some((def_id, initialized)) = stmt.local else {
                return Err(invalid(
                    "reduction_prelude_requires_local_statement",
                    stmt.id.0,
                ));
            };
            if !initialized {
                return Err(invalid(
                    "reduction_prelude_requires_initialized_local",
                    stmt.id.0,
                ));
            }
            checks.check_def(def_id)?;
            let is_converted = converted_slots
                .iter()
                .any(|&(authored, _)| authored == def_id);
            if authored_binders.contains(&def_id) && !is_converted {
                return Err(invalid(
                    "reduction_prelude_requires_raw_binding",
                    reduction.0,
                ));
            }
            if next_slot < converted_slots.len() && converted_slots[next_slot].0 == def_id {
                next_slot += 1;
            }
        }
        let final_def = facts
            .prelude
            .last()
            .and_then(|stmt| stmt.local)
            .map(|(id, _)| id);
        let expected_final = converted_slots.last().map(|(id, _)| *id);
        if next_slot != converted_slots.len() || final_def != expected_final {
            return Err(invalid(
                "reduction_prelude_requires_authored_final_binder",
                reduction.0,
            ));
        }
    }

    Ok(())
}

/// Validate loop-head conversion witnesses against their owning loop body.
pub(super) fn validate_converted_binders(
    artifact: &HirArtifact,
    presentation: &radix_hir::HirPresentation,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    use radix_hir::visit::HirVisitor;
    use radix_hir::{HirExpressionKind as E, HirStatementKind as S};

    if presentation.loops.converted_binders.is_empty() {
        return Ok(());
    }

    enum StatementKind {
        Other,
        Local,
        Conversion,
    }
    #[derive(Default)]
    struct Inventory {
        loops: Vec<(
            radix_hir::HirId,
            Vec<radix_types::DefId>,
            Vec<(radix_hir::HirId, StatementKind)>,
        )>,
    }
    impl HirVisitor for Inventory {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            let facts = match &expr.kind {
                E::For { binding, body, .. } => Some((vec![*binding], body)),
                E::ForLockstep { bindings, body, .. } | E::ForRange { bindings, body, .. } => {
                    Some((bindings.iter().map(|(id, _)| *id).collect(), body))
                }
                _ => None,
            };
            if let Some((binders, body)) = facts {
                let statements = body
                    .statements
                    .iter()
                    .map(|stmt| {
                        let kind = match &stmt.kind {
                            S::Local(local)
                                if matches!(
                                    local.init.as_ref().map(|init| &init.kind),
                                    Some(E::Conversion { .. })
                                ) =>
                            {
                                StatementKind::Conversion
                            }
                            S::Local(_) => StatementKind::Local,
                            _ => StatementKind::Other,
                        };
                        (stmt.id, kind)
                    })
                    .collect();
                self.loops.push((expr.id, binders, statements));
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut inventory = Inventory::default();
    inventory.visit_program(&artifact.hir);
    for hook in &presentation.test_hooks {
        inventory.visit_block(&hook.body);
    }
    let invalid = |issue, anchor| HirArtifactError::InvalidPresentation { issue, anchor };
    let mut seen = FxHashSet::default();
    for record in &presentation.loops.converted_binders {
        checks
            .check_hir(record.expr)
            .map_err(|_| invalid("converted_binder_missing_owner", record.expr.0))?;
        checks
            .check_hir(record.local_stmt)
            .map_err(|_| invalid("converted_binder_missing_local", record.local_stmt.0))?;
        checks
            .check_def(record.binder)
            .map_err(|_| invalid("converted_binder_missing_def", record.binder.0))?;
        if !seen.insert((record.expr, record.binder)) {
            return Err(invalid("duplicate_converted_binder", record.expr.0));
        }
        let mut owners = inventory
            .loops
            .iter()
            .filter(|(id, _, _)| *id == record.expr);
        let Some((_, binders, statements)) = owners.next() else {
            return Err(invalid("converted_binder_owner_not_loop", record.expr.0));
        };
        if owners.next().is_some() {
            return Err(invalid("converted_binder_owner_collision", record.expr.0));
        }
        if !binders.contains(&record.binder) {
            return Err(invalid("converted_binder_not_head", record.binder.0));
        }
        let mut matching = statements.iter().filter(|(id, _)| *id == record.local_stmt);
        let Some((_, kind)) = matching.next() else {
            return Err(invalid(
                "converted_binder_local_not_in_body",
                record.local_stmt.0,
            ));
        };
        if matching.next().is_some() {
            return Err(invalid(
                "converted_binder_local_collision",
                record.local_stmt.0,
            ));
        }
        match kind {
            StatementKind::Other => {
                return Err(invalid(
                    "converted_binder_statement_not_local",
                    record.local_stmt.0,
                ));
            }
            StatementKind::Local => {
                return Err(invalid(
                    "converted_binder_local_not_conversion",
                    record.local_stmt.0,
                ));
            }
            StatementKind::Conversion => {}
        }
    }
    Ok(())
}

/// Check attachment ownership, comment symbols, and optional entry/region anchors.
///
/// `owner_ids` must come from the already uniqueness-checked owner inventory.
/// Owners may have no attachment; attachments may not share or invent an owner.
/// Empty leading-trivia lists are legal. This checks ownership and symbol bounds,
/// not trivia ordering, source-span containment, or the anchor's owner kind.
pub(super) fn validate_presentation_attachments(
    presentation: &radix_hir::HirPresentation,
    owner_ids: &FxHashSet<u32>,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    // Prevent reconstruction from overwriting one owner's trivia with another
    // attachment; comment text must still resolve in the same interner.
    let mut attached_anchors: FxHashSet<u32> = FxHashSet::default();
    for attachment in &presentation.trivia.attachments {
        if !owner_ids.contains(&attachment.anchor.0) {
            return Err(HirArtifactError::DanglingIndex {
                kind: "HirSourceAnchorId",
                index: attachment.anchor.0,
                arena_size: owner_ids.len(),
            });
        }
        if !attached_anchors.insert(attachment.anchor.0) {
            return Err(HirArtifactError::InvalidPresentation {
                issue: "duplicate_attachment_owner",
                anchor: attachment.anchor.0,
            });
        }
        for trivia in &attachment.leading {
            if let radix_hir::HirTrivia::CommentLine { text, .. } = trivia {
                checks.check_symbol(*text)?;
            }
        }
    }

    // The entry-start anchor, when present, must name a registered owner.
    if let Some(anchor) = presentation.trivia.entry.start_anchor()
        && !owner_ids.contains(&anchor.0)
    {
        return Err(HirArtifactError::DanglingIndex {
            kind: "HirSourceAnchorId",
            index: anchor.0,
            arena_size: owner_ids.len(),
        });
    }

    // Region text shares the artifact interner; its optional anchor shares
    // the presentation owner namespace rather than the semantic ID namespace.
    if let Some(region) = presentation.trivia.region.as_ref() {
        checks.check_symbol(region.name)?;
        for line in &region.doc {
            checks.check_symbol(*line)?;
        }
        if let Some(anchor) = region.anchor.as_ref()
            && !owner_ids.contains(&anchor.0)
        {
            return Err(HirArtifactError::DanglingIndex {
                kind: "HirSourceAnchorId",
                index: anchor.0,
                arena_size: owner_ids.len(),
            });
        }
    }

    Ok(())
}

/// Check uniqueness and owner consistency of block/program end anchors.
///
/// Ends without trivia need no owner record. Owner uniqueness is checked by the
/// caller; this helper checks collisions and the end-kind relationships below.
/// `BlockEnd` owners need membership in the combined block/program end set, while
/// `ProgramEnd` owners must match the program end exactly. Matching these records
/// to the HIR blocks' own `end` fields or to source spans is not checked here.
pub(super) fn validate_presentation_structural_ends(
    presentation: &radix_hir::HirPresentation,
) -> Result<(), HirArtifactError> {
    // Lowering allocates all anchors from one arena; only ends with trivia
    // are registered as owners.
    let mut end_ids: FxHashSet<u32> = FxHashSet::default();
    for end in &presentation.trivia.block_ends {
        if !end_ids.insert(end.id.0) {
            return Err(HirArtifactError::InvalidPresentation {
                issue: "duplicate_block_end_anchor",
                anchor: end.id.0,
            });
        }
    }
    if !end_ids.insert(presentation.trivia.program_end.id.0) {
        return Err(HirArtifactError::InvalidPresentation {
            issue: "program_end_collides_with_block_end",
            anchor: presentation.trivia.program_end.id.0,
        });
    }
    for owner in &presentation.trivia.owners {
        match owner.kind {
            radix_hir::HirTriviaOwnerKind::BlockEnd => {
                if !end_ids.contains(&owner.id.0) {
                    return Err(HirArtifactError::InvalidPresentation {
                        issue: "block_end_owner_without_end",
                        anchor: owner.id.0,
                    });
                }
            }
            radix_hir::HirTriviaOwnerKind::ProgramEnd => {
                if owner.id != presentation.trivia.program_end.id {
                    return Err(HirArtifactError::InvalidPresentation {
                        issue: "program_end_owner_mismatch",
                        anchor: owner.id.0,
                    });
                }
            }
            radix_hir::HirTriviaOwnerKind::Item
            | radix_hir::HirTriviaOwnerKind::Statement
            | radix_hir::HirTriviaOwnerKind::Member
            | radix_hir::HirTriviaOwnerKind::UnionSharedField { .. }
            | radix_hir::HirTriviaOwnerKind::Entry
            | radix_hir::HirTriviaOwnerKind::Region
            | radix_hir::HirTriviaOwnerKind::Continuation => {
                if end_ids.contains(&owner.id.0) {
                    return Err(HirArtifactError::InvalidPresentation {
                        issue: "end_anchor_reused_as_owner",
                        anchor: owner.id.0,
                    });
                }
            }
        }
    }

    Ok(())
}

/// Check completeness and internal consistency of the root unit's eligibility report.
///
/// Each function item, struct method, and required interface method needs exactly
/// one keyed row. Extra rows are accepted if their IDs pass ordinary membership;
/// no entry-body row is required. This check does not run for carried providers,
/// whose persisted subset has no eligibility report.
///
/// `Proven` rows have no reasons. `Conditional` rows have a nonempty list containing
/// only `Generic` reasons; every other nonproven row also needs a reason. Both
/// proven and conditional rows may depend only on proven rows, and neither may
/// belong to a recursive dependency component or have a self-edge. Other statuses
/// can retain recursive or unresolved dependencies as explicit nonproof facts.
///
/// A dependency with no report row needs a matching `UnresolvedDependency` reason;
/// that target is intentionally not required to be a registered definition. Such
/// reasons must name actual dependency edges. `Dependency` reasons use ordinary
/// definition membership, and legality reasons need a nonempty diagnostic code.
/// The report's body analysis, dependency completeness, and diagnostic contents
/// are not verified here. Any inconsistency detected below returns
/// `HirArtifactError::MalformedSnapshot`; definition membership failures propagate
/// `HirArtifactError::DanglingIndex`. The artifact is never changed.
pub(super) fn validate_kernel_eligibility(
    hir: &radix_hir::HirModule,
    eligibility: &crate::artifact::KernelEligibilityWire,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    use crate::artifact::{EligibilityReasonWire as R, EligibilityStatusWire as S};
    let malformed = |detail: String| HirArtifactError::MalformedSnapshot {
        kind: "kernel eligibility",
        detail,
    };
    // Build the complete row map before checking dependencies: serialized order
    // is not a call-graph ordering, and forward edges must remain valid.
    let mut rows = FxHashMap::default();
    for (id, row) in &eligibility.functions {
        checks.check_def_with_kinds(
            *id,
            &[ExternalDefKind::Function, ExternalDefKind::Method],
            "kernel eligibility function",
        )?;
        if rows.insert(*id, row).is_some() {
            return Err(malformed(format!("duplicate callable DefId({})", id.0)));
        }
    }
    // Required interface signatures are callable identities even without a body.
    // The report must retain their nonproof state rather than treating absence as success.
    let mut required = Vec::new();
    for item in &hir.items {
        match &item.kind {
            radix_hir::HirItemKind::Function(_) => required.push(item.def_id),
            radix_hir::HirItemKind::Struct(strukt) => {
                required.extend(strukt.methods.iter().map(|method| method.def_id));
            }
            radix_hir::HirItemKind::Interface(interface) => {
                required.extend(interface.methods.iter().map(|method| method.def_id));
            }
            _ => {}
        }
    }
    for id in required {
        if !rows.contains_key(&id) {
            return Err(malformed(format!("missing callable DefId({})", id.0)));
        }
    }
    for (id, row) in &eligibility.functions {
        if row.status == S::Proven && !row.reasons.is_empty() {
            return Err(malformed(format!(
                "proven callable DefId({}) has missing proofs",
                id.0
            )));
        }
        if row.status == S::Conditional
            && (row.reasons.is_empty()
                || !row
                    .reasons
                    .iter()
                    .all(|reason| matches!(reason, R::Generic)))
        {
            return Err(malformed(format!(
                "conditional callable DefId({}) has no generic condition",
                id.0
            )));
        }
        if row.status != S::Proven && row.reasons.is_empty() {
            return Err(malformed(format!(
                "nonproven callable DefId({}) has no reason",
                id.0
            )));
        }
        // Conditional means only generic work remains; it cannot hide a missing
        // callee proof. Rejected/unproven rows may keep unresolved targets explicitly.
        for dependency in &row.dependencies {
            if !rows.contains_key(dependency) && !row.reasons.iter().any(|reason| matches!(reason, R::UnresolvedDependency(target) if target == dependency)) {
                return Err(malformed(format!("call edge DefId({}) has no proof or unresolved reason", dependency.0)));
            }
            if matches!(row.status, S::Proven | S::Conditional)
                && !rows
                    .get(dependency)
                    .is_some_and(|callee| callee.status == S::Proven)
            {
                return Err(malformed(format!(
                    "proven callable DefId({}) has unproven dependency",
                    id.0
                )));
            }
        }
        for reason in &row.reasons {
            match reason {
                R::Dependency(target) => {
                    checks.check_def_with_kinds(
                        *target,
                        &[ExternalDefKind::Function, ExternalDefKind::Method],
                        "kernel eligibility dependency",
                    )?;
                }
                R::UnresolvedDependency(target) if !row.dependencies.contains(target) => {
                    return Err(malformed(format!(
                        "unresolved DefId({}) is not a call edge",
                        target.0
                    )));
                }
                R::Legality(error) if error.code.is_empty() => {
                    return Err(malformed(
                        "legality reason has no diagnostic code".to_owned(),
                    ));
                }
                _ => {}
            }
        }
    }
    // Status/reason checks alone could accept a cycle of mutually proven rows.
    // SCCs expose mutual recursion; singleton components still need a self-edge
    // check. Missing-row successors are graph leaves, not newly established proofs.
    let nodes = rows.keys().copied().collect();
    let edges: FxHashMap<_, _> = rows
        .iter()
        .map(|(id, row)| (*id, row.dependencies.clone()))
        .collect();
    let components = radix_types::type_graph::strongly_connected_components(&nodes, &edges);
    let mut sizes = FxHashMap::<usize, usize>::default();
    for component in components.values() {
        *sizes.entry(*component).or_default() += 1;
    }
    for (id, row) in rows {
        let recursive = sizes[&components[&id]] > 1 || row.dependencies.contains(&id);
        if matches!(row.status, S::Proven | S::Conditional) && recursive {
            return Err(malformed(format!(
                "proven callable DefId({}) has recursive dependency",
                id.0
            )));
        }
    }
    Ok(())
}
