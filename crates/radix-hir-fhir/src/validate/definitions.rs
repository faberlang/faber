use super::*;

/// Collect definitions declared locally by this artifact's own HIR (items, entry block,
/// presentation test hooks, and generated backward companions), excluding imported resolver
/// interfaces and carried provider units.
pub(super) fn collect_local_hir_defs(artifact: &HirArtifact) -> FxHashSet<radix_types::DefId> {
    let mut registry = FxHashSet::default();
    collect_item_defs(&artifact.hir.items, &mut registry);
    if let Some(ref entry) = artifact.hir.entry {
        collect_block_defs(entry, &mut registry);
    }
    for hook in &artifact.presentation.test_hooks {
        collect_block_defs(&hook.body, &mut registry);
    }
    collect_authored_type_space_defs(&artifact.presentation.authored_types, &mut registry);
    for entry in &artifact.radix_lanes {
        if let Some(backward) = &entry.backward {
            registry.insert(backward.companion_def_id);
            if let Some(saved) = &backward.forward_saved {
                registry.insert(saved.companion_def_id);
                registry.insert(saved.saves_def_id);
            }
        }
    }
    for coord in &artifact.presentation.loops.labeled_coordinates {
        if coord.stmt_id.is_none() {
            registry.insert(coord.label_local);
        }
    }
    for candidate in &artifact.presentation.loops.group_key_candidates {
        registry.insert(candidate.def_id);
    }
    registry
}

fn collect_authored_type_space_defs(
    authored_types: &[radix_hir::HirAuthoredTypeUse],
    registry: &mut FxHashSet<radix_types::DefId>,
) {
    fn walk_form(form: &radix_hir::HirTypeForm, registry: &mut FxHashSet<radix_types::DefId>) {
        for arg in &form.args {
            match arg {
                radix_hir::HirTypeFormArg::Type(child) => walk_form(child, registry),
                radix_hir::HirTypeFormArg::Space(space) => collect_space_expr_defs(space, registry),
                radix_hir::HirTypeFormArg::Size(_)
                | radix_hir::HirTypeFormArg::Name(_)
                | radix_hir::HirTypeFormArg::Range(_)
                | radix_hir::HirTypeFormArg::Policy(_) => {}
            }
        }
    }
    for authored in authored_types {
        walk_form(&authored.form, registry);
    }
}

// ---------------------------------------------------------------------------
// Referential integrity validation
// ---------------------------------------------------------------------------

/// Collect the artifact's local accepted identities and generated backward companions.
///
/// HIR declarations, selected binding sites, library entries, and imported
/// nominal exports supply membership. Provider definitions are added separately after
/// local projection identities are registered. Backward companions have no HIR item, but their lane
/// metadata declares the identities that generated function references resolve to.
/// This set does not prove uniqueness or definition kind. Ordinary references
/// pass if present here or if `is_builtin` accepts them.
pub(super) fn collect_def_registry(artifact: &HirArtifact) -> FxHashSet<radix_types::DefId> {
    let mut registry =
        collect_def_registry_for_parts(&artifact.hir, &artifact.libraries, &artifact.resolver);
    for hook in &artifact.presentation.test_hooks {
        collect_block_defs(&hook.body, &mut registry);
    }
    collect_authored_type_space_defs(&artifact.presentation.authored_types, &mut registry);
    for entry in &artifact.radix_lanes {
        if let Some(backward) = &entry.backward {
            registry.insert(backward.companion_def_id);
            if let Some(saved) = &backward.forward_saved {
                registry.insert(saved.companion_def_id);
                registry.insert(saved.saves_def_id);
            }
        }
    }
    registry
}

/// Register synthetic size-read paths only after validating their projection rows.
pub(super) fn register_assoc_size_paths(
    types: &radix_types::TypeTableSnapshot,
    registry: &mut FxHashSet<radix_types::DefId>,
    interner: &[String],
) -> Result<(), HirArtifactError> {
    let mut paths = FxHashSet::default();
    for &(path, base, index) in types.assoc_size_value_indices() {
        let valid_base = !base.is_builtin() && registry.contains(&base);
        let valid_index = match types.indices().get(index.0 as usize) {
            Some(radix_types::IndexExpr::Param(symbol)) => interner
                .get(symbol.0 as usize)
                .is_some_and(|name| radix_types::parse_assoc_size(name).is_some()),
            _ => false,
        };
        if !valid_base
            || !valid_index
            || path.is_builtin()
            || path == radix_types::DefId::INVALID
            || registry.contains(&path)
            || !paths.insert(path)
        {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "associated-size value projections",
                detail: "invalid projection identity, base, or index".to_owned(),
            });
        }
    }
    registry.extend(paths);
    Ok(())
}

/// Register synthetic reduction-scoped `DefId`s from labeled `at [axis: pos]`
/// coordinates (`stmt_id == None`) and fresh `per [name]` grouping key candidates
/// only after validating each record against its owning `Reduction` node.
pub(super) fn register_query_presentation_defs(
    artifact: &HirArtifact,
    registry: &mut FxHashSet<radix_types::DefId>,
) -> Result<(), HirArtifactError> {
    let loops = &artifact.presentation.loops;
    if loops
        .labeled_coordinates
        .iter()
        .all(|c| c.stmt_id.is_some())
        && loops.group_key_candidates.is_empty()
    {
        return Ok(());
    }

    use radix_hir::visit::HirVisitor;

    struct ReductionEntry {
        coordinates: Vec<radix_types::DefId>,
        group_path_slots: Option<Vec<Option<radix_types::DefId>>>,
    }

    #[derive(Default)]
    struct ReductionIndex {
        by_id: std::collections::HashMap<radix_hir::HirId, Vec<ReductionEntry>>,
    }

    impl HirVisitor for ReductionIndex {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            if let radix_hir::HirExpressionKind::Reduction {
                coordinates, group, ..
            } = &expr.kind
            {
                let group_path_slots = group.as_deref().map(|group_expr| {
                    radix_hir::reduction_group_keys(group_expr)
                        .into_iter()
                        .map(|key| match key.kind {
                            radix_hir::HirExpressionKind::Path(def_id) => Some(def_id),
                            _ => None,
                        })
                        .collect()
                });
                self.by_id.entry(expr.id).or_default().push(ReductionEntry {
                    coordinates: coordinates.iter().map(|(def_id, _)| *def_id).collect(),
                    group_path_slots,
                });
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }

    let mut index = ReductionIndex::default();
    index.visit_program(&artifact.hir);
    for hook in &artifact.presentation.test_hooks {
        index.visit_block(&hook.body);
    }

    let mut labeled_locals = FxHashSet::default();
    for coord in &loops.labeled_coordinates {
        if coord.stmt_id.is_some() {
            continue;
        }
        let Some([reduction]) = index.by_id.get(&coord.expr).map(Vec::as_slice) else {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "labeled coordinates",
                detail: "labeled reduction coordinate owner is missing or ambiguous".to_owned(),
            });
        };
        let valid_pos = reduction
            .coordinates
            .get(coord.slot as usize)
            .is_some_and(|pos_def| *pos_def == coord.position_local);
        let valid_label_sym = (coord.label.0 as usize) < artifact.interner.len();
        if !valid_pos
            || !valid_label_sym
            || coord.label_local.is_builtin()
            || coord.label_local == radix_types::DefId::INVALID
            || registry.contains(&coord.label_local)
            || !labeled_locals.insert(coord.label_local)
        {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "labeled coordinates",
                detail: "invalid labeled reduction coordinate binding, slot, or label".to_owned(),
            });
        }
    }
    registry.extend(labeled_locals);

    let mut candidate_owners: std::collections::HashMap<radix_types::DefId, radix_hir::HirId> =
        std::collections::HashMap::new();
    for candidate in &loops.group_key_candidates {
        let Some([reduction]) = index.by_id.get(&candidate.expr).map(Vec::as_slice) else {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "group key candidates",
                detail: "group key candidate owner is missing or ambiguous".to_owned(),
            });
        };
        let Some(group_path_slots) = reduction.group_path_slots.as_deref() else {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "group key candidates",
                detail: "group key candidate owner has no grouping clause".to_owned(),
            });
        };
        let valid_slot = group_path_slots
            .get(candidate.slot as usize)
            .is_some_and(|slot_def| *slot_def == Some(candidate.def_id));
        let valid_sym = (candidate.name.0 as usize) < artifact.interner.len();
        let owner_ok = match candidate_owners.get(&candidate.def_id) {
            Some(existing_owner) => *existing_owner == candidate.expr,
            None => !registry.contains(&candidate.def_id),
        };
        if !valid_slot
            || !valid_sym
            || !owner_ok
            || candidate.def_id.is_builtin()
            || candidate.def_id == radix_types::DefId::INVALID
        {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "group key candidates",
                detail: "invalid group key candidate binding, slot, or symbol".to_owned(),
            });
        }
        candidate_owners.insert(candidate.def_id, candidate.expr);
    }
    registry.extend(candidate_owners.into_keys());
    Ok(())
}

/// Add the definition sites owned by provider-carried units to the
/// consumer's registry. A consumer's library-call signatures legitimately
/// name nominal defs owned by a provider (for example `fault.IoFault` in the
/// `err_ty` of an imported `fs` function), and those defs are absent from the
/// consumer's own arenas and resolver snapshot. Without them the referential
/// walk rejects valid consumer tables with a false `DanglingIndex`.
pub(super) fn collect_carried_provider_defs(
    units: &std::collections::BTreeMap<String, crate::artifact::ProviderCarriageEntryWire>,
    registry: &mut FxHashSet<radix_types::DefId>,
) {
    use crate::artifact::ProviderCarriageEntryWire;

    for entry in units.values() {
        let ProviderCarriageEntryWire::Unit(provider) = entry else {
            continue;
        };
        registry.extend(collect_def_registry_for_parts(
            &provider.hir,
            &radix_hir::LibraryRegistry::default(),
            &provider.resolver,
        ));
        for entry in &provider.radix_lanes {
            if let Some(backward) = &entry.backward {
                registry.insert(backward.companion_def_id);
                if let Some(saved) = &backward.forward_saved {
                    registry.insert(saved.companion_def_id);
                    registry.insert(saved.saves_def_id);
                }
            }
        }
        collect_carried_provider_defs(&provider.nested, registry);
    }
}

/// Gather identities accepted for one HIR/library/resolver combination.
///
/// Library identities and imported nominal/method exports stand in for declarations
/// absent from local HIR. Type-arena references and conversion-row function uses do
/// not create membership. A set records existence, not duplicate-definition errors.
/// Entry-annotation contract IDs establish membership here, unlike item-annotation contracts;
/// pattern constructor references are validated against enum declarations separately.
pub(super) fn collect_def_registry_for_parts(
    hir: &radix_hir::HirModule,
    libraries: &radix_hir::LibraryRegistry,
    resolver: &crate::artifact::ResolverSnapshot,
) -> FxHashSet<radix_types::DefId> {
    let mut registry = FxHashSet::default();

    collect_item_defs(&hir.items, &mut registry);

    if let Some(ref entry) = hir.entry {
        collect_block_defs(entry, &mut registry);
    }

    // Entry contracts also establish membership here, unlike item-annotation
    // contracts. Their later membership check is not independent evidence of
    // a declaration; expression payloads can contribute actual binding sites.
    for ann in &hir.entry_annotations {
        if let Some(def_id) = ann.contract_id {
            registry.insert(def_id);
        }
        for field in &ann.fields {
            if let radix_hir::HirAnnotationValue::Expr(ref e) = field.value {
                collect_expr_defs(e, &mut registry);
            }
        }
    }

    // Imported library identities can lack local HIR declarations. Both keys
    // and payload IDs are accepted; collection does not prove they agree.
    for def_id in libraries.bindings.keys() {
        registry.insert(*def_id);
    }
    for binding in libraries.bindings.values() {
        registry.insert(binding.local_def_id);
    }
    for def_id in libraries.items.keys() {
        registry.insert(*def_id);
    }
    for item in libraries.items.values() {
        registry.insert(item.def_id);
    }
    for def_id in libraries.exports.keys() {
        registry.insert(*def_id);
    }
    for (pair, _) in libraries.reexports.keys() {
        registry.insert(*pair);
    }
    // Registry conversion rows name ordinary in-tree functions; their def
    // sites come from the HIR walk above, so a row naming any other def
    // fails the membership check below instead of self-blessing here.

    // Imported-nominal def sites from the resolver snapshot. The resolver
    // allocates imported nominal types (structs, enums, interfaces) as fresh
    // unit-local DefIds and carries each one as a file-interface export
    // identity (`Struct` exports and `Type` exports with `Some(def_id)`); the
    // definition site lives only in the resolver snapshot on the wire, not
    // in a serialized resolver symbol map. Without collecting these sites,
    // valid imported nominal references would fail membership checks. The
    // type arena uses the same identities for Struct/Enum/Interface; a def
    // mentioned only by that arena does not establish its own membership.
    for (_, iface) in &resolver.file_interfaces {
        for (_, export) in &iface.exports {
            match export {
                crate::artifact::FileExportSnapshot::Struct {
                    def_id, methods, ..
                } => {
                    registry.insert(*def_id);
                    for method in methods {
                        registry.insert(method.def_id);
                    }
                }
                crate::artifact::FileExportSnapshot::Enum {
                    def_id, variants, ..
                } => {
                    registry.insert(*def_id);
                    for variant in variants {
                        registry.insert(variant.def_id);
                    }
                }
                crate::artifact::FileExportSnapshot::Space {
                    def_id,
                    axes,
                    methods,
                    ..
                } => {
                    registry.insert(*def_id);
                    for (_, axis_def) in axes {
                        registry.insert(*axis_def);
                    }
                    for (_, method_def) in methods {
                        registry.insert(*method_def);
                    }
                }
                crate::artifact::FileExportSnapshot::Type {
                    def_id: Some(d), ..
                } => {
                    registry.insert(*d);
                }
                crate::artifact::FileExportSnapshot::Type { def_id: None, .. }
                | crate::artifact::FileExportSnapshot::Function(_) => {}
            }
        }
    }

    registry
}

/// Collect only variant identities backed by a declaration, not arbitrary pattern references.
pub(super) fn collect_variant_registry(
    hir: &radix_hir::HirModule,
    resolver: &crate::artifact::ResolverSnapshot,
) -> FxHashSet<radix_types::DefId> {
    let mut variants = FxHashSet::default();
    for item in &hir.items {
        if let radix_hir::HirItemKind::Enum(decl) = &item.kind {
            variants.extend(decl.variants.iter().map(|variant| variant.def_id));
        }
    }
    for (_, interface) in &resolver.file_interfaces {
        for (_, export) in &interface.exports {
            if let crate::artifact::FileExportSnapshot::Enum { variants: rows, .. } = export {
                variants.extend(rows.iter().map(|variant| variant.def_id));
            }
        }
    }
    variants
}

/// Register item-owned identities and bindings reachable from their payloads.
///
/// Folded constants retain authored subtrees on the wire; those subtrees contribute
/// identities too. Imported declarations are represented by the import's local IDs.
pub(super) fn collect_item_defs(
    items: &[radix_hir::HirItem],
    registry: &mut FxHashSet<radix_types::DefId>,
) {
    use radix_hir::HirItemKind;

    for item in items {
        registry.insert(item.def_id);
        for ann in &item.annotations {
            collect_annotation_defs(ann, registry);
        }
        match &item.kind {
            HirItemKind::Function(func) => {
                collect_function_defs(func, registry);
            }
            HirItemKind::Struct(s) => {
                for tp in &s.type_params {
                    registry.insert(tp.def_id);
                }
                for field in &s.fields {
                    registry.insert(field.def_id);
                    for ann in &field.annotations {
                        collect_annotation_defs(ann, registry);
                    }
                    if let Some(ref init) = field.init {
                        collect_expr_defs(init, registry);
                    }
                }
                for method in &s.methods {
                    registry.insert(method.def_id);
                    for ann in &method.annotations {
                        collect_annotation_defs(ann, registry);
                    }
                    collect_function_defs(&method.func, registry);
                }
            }
            HirItemKind::Enum(e) => {
                for tp in &e.type_params {
                    registry.insert(tp.def_id);
                }
                for variant in &e.variants {
                    registry.insert(variant.def_id);
                }
            }
            HirItemKind::Interface(iface) => {
                for tp in &iface.type_params {
                    registry.insert(tp.def_id);
                }
                for size in &iface.sizes {
                    registry.insert(size.def_id);
                    for ann in &size.annotations {
                        collect_annotation_defs(ann, registry);
                    }
                }
                // A required signature is a definition site on the wire: its
                // def_id is the identity member trivia and a type-parameter
                // bound call target. Struct methods register above; without
                // this row the validator rejects those keys as dangling.
                for method in &iface.methods {
                    registry.insert(method.def_id);
                    for param in &method.params {
                        collect_param_defs(param, registry);
                    }
                }
            }
            HirItemKind::TypeAlias(a) => {
                for tp in &a.type_params {
                    registry.insert(tp.def_id);
                }
            }
            HirItemKind::Schema(_schema) => {
                // The item def_id is registered above; schema columns carry
                // symbols and type ids, never def ids of their own.
            }
            HirItemKind::Constant(c) => {
                collect_expr_defs(&c.value, registry);
                // A `comptime { … }` initializer keeps its authored body in
                // `statica.authored` after folding replaced `value`; that body
                // is still on the wire, so its defs must be registered too.
                if let Some(statica) = &c.statica
                    && let Some(authored) = &statica.authored
                {
                    collect_expr_defs(authored, registry);
                }
            }
            HirItemKind::Import(imp) => {
                for ii in &imp.items {
                    registry.insert(ii.def_id);
                }
            }
            HirItemKind::Space(space) => {
                for tp in &space.type_params {
                    registry.insert(tp.def_id);
                }
                for param in &space.value_params {
                    collect_param_defs(param, registry);
                }
                for axis in &space.axes {
                    registry.insert(axis.def_id);
                    for ann in &axis.annotations {
                        collect_annotation_defs(ann, registry);
                    }
                    collect_expr_defs(&axis.domain, registry);
                }
                if let Some(derived) = &space.derived {
                    collect_space_expr_defs(derived, registry);
                }
                for constraint in &space.constraints {
                    for ann in &constraint.annotations {
                        collect_annotation_defs(ann, registry);
                    }
                    collect_expr_defs(&constraint.predicate, registry);
                }
                for method in &space.methods {
                    registry.insert(method.def_id);
                    for ann in &method.annotations {
                        collect_annotation_defs(ann, registry);
                    }
                    collect_expr_defs(&method.body, registry);
                }
            }
        }
    }
}

pub(super) fn collect_space_expr_defs(
    space: &radix_hir::HirSpaceExpr,
    registry: &mut FxHashSet<radix_types::DefId>,
) {
    match &space.kind {
        radix_hir::HirSpaceExprKind::Named { .. } => {}
        radix_hir::HirSpaceExprKind::Paren(inner)
        | radix_hir::HirSpaceExprKind::Specialize { base: inner, .. } => {
            collect_space_expr_defs(inner, registry);
        }
        radix_hir::HirSpaceExprKind::Apply { base, args } => {
            collect_space_expr_defs(base, registry);
            for arg in args {
                collect_expr_defs(arg, registry);
            }
        }
        radix_hir::HirSpaceExprKind::Binder {
            binder_def_id,
            domain,
            body,
            ..
        } => {
            registry.insert(*binder_def_id);
            collect_space_expr_defs(domain, registry);
            collect_space_expr_defs(body, registry);
        }
        radix_hir::HirSpaceExprKind::Refine { base, constraints } => {
            collect_space_expr_defs(base, registry);
            for constraint in constraints {
                for ann in &constraint.annotations {
                    collect_annotation_defs(ann, registry);
                }
                collect_expr_defs(&constraint.predicate, registry);
            }
        }
        radix_hir::HirSpaceExprKind::Mapping {
            domain: left,
            codomain: right,
        }
        | radix_hir::HirSpaceExprKind::Binary { left, right, .. }
        | radix_hir::HirSpaceExprKind::Relation { left, right } => {
            collect_space_expr_defs(left, registry);
            collect_space_expr_defs(right, registry);
        }
    }
}

/// Register generic parameters, value parameters, and nested sites in defaults
/// or the body; the caller registers the function and its annotations. Defaults
/// can introduce closures, `itera` bindings, and `cape` bindings; skipping them
/// false-rejects a valid artifact at `check_def`.
pub(super) fn collect_function_defs(
    func: &radix_hir::HirFunction,
    registry: &mut FxHashSet<radix_types::DefId>,
) {
    for tp in &func.type_params {
        registry.insert(tp.def_id);
    }
    for param in &func.params {
        collect_param_defs(param, registry);
    }
    if let Some(ref cli) = func.cli_args {
        collect_param_defs(cli, registry);
    }
    if let Some(ref body) = func.body {
        collect_block_defs(body, registry);
    }
}

/// Register a parameter and any binding sites nested in its optional default.
pub(super) fn collect_param_defs(
    param: &radix_hir::HirParam,
    registry: &mut FxHashSet<radix_types::DefId>,
) {
    registry.insert(param.def_id);
    if let Some(ref init) = param.default {
        collect_expr_defs(init, registry);
    }
}

/// Collect definition-site `DefIds` from a HIR block, recursing into
/// statements and expressions.
pub(super) fn collect_block_defs(
    block: &radix_hir::HirBlock,
    registry: &mut FxHashSet<radix_types::DefId>,
) {
    use radix_hir::HirStatementKind;

    for stmt in &block.statements {
        if let HirStatementKind::Local(local) = &stmt.kind {
            registry.insert(local.def_id);
        }
        collect_stmt_expr_defs(&stmt.kind, registry);
    }
    if let Some(ref expr) = block.expr {
        collect_expr_defs(expr, registry);
    }
}

/// Collect bindings nested in a statement's executable expression/block payloads.
///
/// The caller registers the local statement's own definition; this helper reaches
/// any further definitions introduced inside its initializer or guarded bodies.
pub(super) fn collect_stmt_expr_defs(
    kind: &radix_hir::HirStatementKind,
    registry: &mut FxHashSet<radix_types::DefId>,
) {
    use radix_hir::HirStatementKind;
    match kind {
        HirStatementKind::Local(local) => {
            if let Some(ref init) = local.init {
                collect_expr_defs(init, registry);
            }
        }
        HirStatementKind::Expr(expr)
        | HirStatementKind::Return(Some(expr))
        | HirStatementKind::ReturnThread(Some(expr))
        | HirStatementKind::ReduceNext(expr) => {
            collect_expr_defs(expr, registry);
        }
        HirStatementKind::IncDec(inc) => {
            collect_expr_defs(&inc.target, registry);
        }
        HirStatementKind::Guard(cust) => {
            for clause in &cust.clauses {
                collect_expr_defs(&clause.cond, registry);
                collect_block_defs(&clause.body, registry);
            }
        }
        HirStatementKind::Break(_)
        | HirStatementKind::Continue(_)
        | HirStatementKind::Pass
        | HirStatementKind::Return(None)
        | HirStatementKind::ReturnThread(None)
        | HirStatementKind::ReduceStop
        | HirStatementKind::UnsupportedReduceStop => {}
    }
}

/// Collect definition-site `DefIds` from annotation expression payloads.
///
/// Annotation expressions may introduce bindings just like body expressions.
/// Contract IDs are references, not declarations, and are not registered here.
pub(super) fn collect_annotation_defs(
    ann: &radix_hir::HirAnnotation,
    registry: &mut FxHashSet<radix_types::DefId>,
) {
    for field in &ann.fields {
        if let radix_hir::HirAnnotationValue::Expr(ref e) = field.value {
            collect_expr_defs(e, registry);
        }
    }
}

/// Collect inline binding sites and their descendants from an expression tree.
///
/// Loops, closures, reductions, and catches introduce definitions without a local
/// statement. Ordinary `Path` and variant-pattern references do not create membership, so a
/// dangling definition cannot validate itself merely by appearing in the HIR tree.
pub(super) fn collect_expr_defs(
    expr: &radix_hir::HirExpression,
    registry: &mut FxHashSet<radix_types::DefId>,
) {
    use radix_hir::HirExpressionKind;
    use radix_hir::HirStatementKind;

    match &expr.kind {
        HirExpressionKind::Path(_)
        | HirExpressionKind::Literal(_)
        | HirExpressionKind::Embed(_)
        | HirExpressionKind::Empty
        | HirExpressionKind::ReadLine
        | HirExpressionKind::Error => {}
        HirExpressionKind::Marked { expr, .. } => collect_expr_defs(expr, registry),
        HirExpressionKind::Reduction {
            source,
            lockstep,
            coordinates,
            walk_coordinates,
            group,
            binding,
            filter,
            body,
            identity,
            prelude,
            raw_binding,
            ..
        } => {
            collect_expr_defs(source, registry);
            for extra in lockstep {
                collect_expr_defs(&extra.source, registry);
                registry.insert(extra.binding.0);
                if let Some((id, _)) = extra.raw_binding {
                    registry.insert(id);
                }
            }
            for (id, _) in coordinates.iter().chain(walk_coordinates) {
                registry.insert(*id);
            }
            if let Some((id, _)) = binding {
                registry.insert(*id);
            }
            if let Some((id, _)) = raw_binding {
                registry.insert(*id);
            }
            for stmt in prelude {
                if let HirStatementKind::Local(local) = &stmt.kind {
                    registry.insert(local.def_id);
                }
                collect_stmt_expr_defs(&stmt.kind, registry);
            }
            if let Some(group) = group {
                collect_expr_defs(group, registry);
            }
            if let Some(filter) = filter {
                collect_expr_defs(filter, registry);
            }
            if let Some(body) = body {
                collect_block_defs(body, registry);
            }
            if let Some(identity) = identity {
                collect_expr_defs(identity, registry);
            }
        }
        HirExpressionKind::CarriedReduction { init, carry, walk } => {
            collect_expr_defs(init, registry);
            registry.insert(carry.0);
            collect_expr_defs(walk, registry);
        }
        HirExpressionKind::CarriedReduce {
            init, carry, nest, ..
        } => {
            collect_expr_defs(init, registry);
            registry.insert(carry.0);
            collect_expr_defs(nest, registry);
        }
        HirExpressionKind::Scan {
            source,
            coordinates,
            group,
            binding,
            body,
            ..
        } => {
            collect_expr_defs(source, registry);
            for (id, _) in coordinates {
                registry.insert(*id);
            }
            registry.insert(binding.0);
            if let Some(group) = group {
                collect_expr_defs(group, registry);
            }
            collect_block_defs(body, registry);
        }
        HirExpressionKind::Sort {
            source,
            binding,
            body,
            ..
        } => {
            collect_expr_defs(source, registry);
            if let Some((id, _)) = binding {
                registry.insert(*id);
            }
            if let Some(body) = body {
                collect_block_defs(body, registry);
            }
        }
        HirExpressionKind::SortKeys { source, range, .. } => {
            collect_expr_defs(source, registry);
            if let Some(range) = range {
                collect_expr_defs(&range.expr, registry);
            }
        }
        HirExpressionKind::ShapedCompare(compare) => {
            collect_expr_defs(compare.operands.left(), registry);
            collect_expr_defs(compare.operands.right(), registry);
        }
        HirExpressionKind::Comptime(inner)
        | HirExpressionKind::Format { value: inner, .. }
        | HirExpressionKind::Unary(_, inner)
        | HirExpressionKind::Ref(_, inner)
        | HirExpressionKind::Deref(inner) => {
            collect_expr_defs(inner, registry);
        }
        HirExpressionKind::CopyInto { target, value } => {
            collect_expr_defs(target, registry);
            collect_expr_defs(value, registry);
        }
        HirExpressionKind::SinkInto { sink, item } => {
            collect_expr_defs(sink, registry);
            collect_expr_defs(item, registry);
        }
        HirExpressionKind::Binary(_, lhs, rhs) | HirExpressionKind::Assign(lhs, rhs) => {
            collect_expr_defs(lhs, registry);
            collect_expr_defs(rhs, registry);
        }
        HirExpressionKind::Call(callee, _, args, _) => {
            collect_expr_defs(callee, registry);
            for arg in args {
                collect_expr_defs(&arg.expr, registry);
            }
        }
        HirExpressionKind::Gradient {
            call,
            selected_arguments,
        } => {
            collect_expr_defs(call, registry);
            for selector in selected_arguments {
                collect_expr_defs(selector, registry);
            }
        }
        HirExpressionKind::MethodCall(receiver, _, _, args, _) => {
            collect_expr_defs(receiver, registry);
            for arg in args {
                collect_expr_defs(&arg.expr, registry);
            }
        }
        HirExpressionKind::Field(target, _) => {
            collect_expr_defs(target, registry);
        }
        HirExpressionKind::Index(target, index) => {
            collect_expr_defs(target, registry);
            collect_expr_defs(index, registry);
        }
        HirExpressionKind::OptionalChain(base, chain) => {
            collect_expr_defs(base, registry);
            match chain {
                radix_hir::HirOptionalChainKind::Member(_) => {}
                radix_hir::HirOptionalChainKind::Index(e) => collect_expr_defs(e, registry),
                radix_hir::HirOptionalChainKind::Call(args) => {
                    for arg in args {
                        collect_expr_defs(&arg.expr, registry);
                    }
                }
            }
        }
        HirExpressionKind::NonNull(base, chain) => {
            collect_expr_defs(base, registry);
            match chain {
                radix_hir::HirNonNullKind::Value | radix_hir::HirNonNullKind::Member(_) => {}
                radix_hir::HirNonNullKind::Index(e) => collect_expr_defs(e, registry),
                radix_hir::HirNonNullKind::Call(args) => {
                    for arg in args {
                        collect_expr_defs(&arg.expr, registry);
                    }
                }
            }
        }
        HirExpressionKind::Block(block) => collect_block_defs(block, registry),
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch,
            else_block,
        } => {
            collect_expr_defs(cond, registry);
            collect_block_defs(then_block, registry);
            if let Some(cape) = then_catch {
                registry.insert(cape.binding_def_id);
                collect_block_defs(&cape.body, registry);
            }
            if let Some(else_block) = else_block {
                collect_block_defs(else_block, registry);
            }
        }
        HirExpressionKind::Match {
            scrutinees, arms, ..
        } => {
            for s in scrutinees {
                collect_expr_defs(s, registry);
            }
            for arm in arms {
                for pat in &arm.patterns {
                    collect_pattern_defs(pat, registry);
                }
                collect_expr_defs(&arm.body, registry);
            }
        }
        HirExpressionKind::PolicyDispatch { arms, .. } => {
            for arm in arms {
                collect_expr_defs(&arm.body, registry);
            }
        }
        HirExpressionKind::PolicyTest { .. } => {}
        HirExpressionKind::For {
            coordinates,
            binding: def_id,
            iter: iterable,
            guard,
            filter,
            body,
            ..
        } => {
            for (coordinate_def_id, _) in coordinates {
                registry.insert(*coordinate_def_id);
            }
            registry.insert(*def_id);
            collect_expr_defs(iterable, registry);
            if let Some(guard) = guard {
                collect_expr_defs(&guard.cond, registry);
            }
            if let Some(filter) = filter {
                collect_expr_defs(filter, registry);
            }
            collect_block_defs(body, registry);
        }
        HirExpressionKind::ForLockstep {
            sources,
            coordinates,
            bindings,
            guard,
            filter,
            body,
            ..
        } => {
            for (coordinate_def_id, _) in coordinates {
                registry.insert(*coordinate_def_id);
            }
            for (binding_def_id, _) in bindings {
                registry.insert(*binding_def_id);
            }
            for source in sources {
                collect_expr_defs(source, registry);
            }
            if let Some(guard) = guard {
                collect_expr_defs(&guard.cond, registry);
            }
            if let Some(filter) = filter {
                collect_expr_defs(filter, registry);
            }
            collect_block_defs(body, registry);
        }
        // Field-walk binders are definition sites recorded on the node with
        // their source spellings.
        HirExpressionKind::ForFields {
            source,
            name_binding,
            value_binding,
            guard,
            filter,
            authored_body,
            steps,
            ..
        } => {
            registry.insert(*name_binding);
            registry.insert(*value_binding);
            collect_expr_defs(source, registry);
            if let Some(guard) = guard {
                collect_expr_defs(&guard.cond, registry);
            }
            if let Some(filter) = filter {
                collect_expr_defs(filter, registry);
            }
            collect_block_defs(authored_body, registry);
            for step in steps {
                collect_block_defs(&step.body, registry);
            }
        }
        // A field map's binder is a definition site recorded on the node.
        HirExpressionKind::MapFields {
            source,
            binder,
            additional,
            name_binding,
            coordinates,
            authored_body,
            steps,
            ..
        } => {
            registry.insert(*binder);
            for (source, def, _) in additional {
                registry.insert(*def);
                collect_expr_defs(source, registry);
            }
            if let Some((def, _)) = name_binding {
                registry.insert(*def);
            }
            for (def, _) in coordinates {
                registry.insert(*def);
            }
            collect_expr_defs(source, registry);
            collect_block_defs(authored_body, registry);
            for step in steps {
                collect_block_defs(&step.body, registry);
            }
        }
        // Range-product binders are definition sites, so paths in the body
        // must be able to resolve them even though no local statement declares them.
        HirExpressionKind::ForRange {
            ranges,
            bindings,
            body,
            ..
        } => {
            for (binding_def_id, _) in bindings {
                registry.insert(*binding_def_id);
            }
            for range in ranges {
                collect_expr_defs(range, registry);
            }
            collect_block_defs(body, registry);
        }
        HirExpressionKind::Range {
            start, end, step, ..
        } => {
            collect_expr_defs(start, registry);
            collect_expr_defs(end, registry);
            if let Some(s) = step {
                collect_expr_defs(s, registry);
            }
        }
        HirExpressionKind::ConversionAssign {
            target,
            source,
            recovery,
            ..
        }
        | HirExpressionKind::ShapedConversionAssign(radix_hir::HirShapedConversionAssign {
            target,
            source,
            recovery,
            ..
        }) => {
            collect_expr_defs(target, registry);
            collect_expr_defs(source, registry);
            if let Some(recovery) = recovery {
                collect_expr_defs(recovery, registry);
            }
        }
        HirExpressionKind::Array(elements) => {
            for elem in elements {
                match elem {
                    radix_hir::HirArrayElement::Expr(e) | radix_hir::HirArrayElement::Spread(e) => {
                        collect_expr_defs(e, registry);
                    }
                    radix_hir::HirArrayElement::Infer(_) => {}
                }
            }
        }
        HirExpressionKind::Struct(_, fields) => {
            for (_, e) in fields {
                collect_expr_defs(e, registry);
            }
        }
        HirExpressionKind::Tuple(elements, _) => {
            for e in elements {
                collect_expr_defs(e, registry);
            }
        }
        HirExpressionKind::FormatCall(_, args) => {
            for a in args {
                collect_expr_defs(a, registry);
            }
        }
        HirExpressionKind::Assert(expr, msg) => {
            collect_expr_defs(expr, registry);
            if let Some(m) = msg {
                collect_expr_defs(m, registry);
            }
        }
        HirExpressionKind::Panic(expr)
        | HirExpressionKind::Throw(expr)
        | HirExpressionKind::TypeCheck { expr, .. } => {
            collect_expr_defs(expr, registry);
        }
        HirExpressionKind::Handled { body, catch } => {
            collect_block_defs(body, registry);
            registry.insert(catch.binding_def_id);
            collect_block_defs(&catch.body, registry);
        }
        HirExpressionKind::Trap(body) => {
            collect_block_defs(body, registry);
        }
        HirExpressionKind::CallDefault { body, default, .. } => {
            collect_block_defs(body, registry);
            collect_expr_defs(default, registry);
        }
        HirExpressionKind::Closure(params, _, _, body) => {
            for param in params {
                collect_param_defs(param, registry);
            }
            collect_expr_defs(body, registry);
        }
        HirExpressionKind::LegacySuspend(inner)
        | HirExpressionKind::ReturnAwait(inner)
        | HirExpressionKind::Await(inner)
        | HirExpressionKind::Yield(inner) => collect_expr_defs(inner, registry),
        HirExpressionKind::Ascribe {
            source, entries, ..
        } => {
            collect_expr_defs(source, registry);
            if let Some(entries) = entries {
                for entry in entries {
                    if let radix_hir::HirObjectKey::Computed(ref e)
                    | radix_hir::HirObjectKey::Spread(ref e) = entry.key
                    {
                        collect_expr_defs(e, registry);
                    }
                    if let Some(ref v) = entry.value {
                        collect_expr_defs(v, registry);
                    }
                }
            }
        }
        HirExpressionKind::PointConstruct { space, fields, .. } => {
            collect_space_expr_defs(space, registry);
            for entry in fields {
                if let radix_hir::HirObjectKey::Computed(ref e)
                | radix_hir::HirObjectKey::Spread(ref e) = entry.key
                {
                    collect_expr_defs(e, registry);
                }
                if let Some(ref v) = entry.value {
                    collect_expr_defs(v, registry);
                }
            }
        }
        HirExpressionKind::SpaceSpecialize { space } => {
            collect_space_expr_defs(space, registry);
        }
        HirExpressionKind::Conversion {
            source, recovery, ..
        }
        | HirExpressionKind::ShapedConversion(radix_hir::HirShapedConversion {
            source,
            recovery,
            ..
        }) => {
            collect_expr_defs(source, registry);
            if let Some(r) = recovery {
                collect_expr_defs(r, registry);
            }
        }
        HirExpressionKind::Widen { operand, .. } => collect_expr_defs(operand, registry),
        HirExpressionKind::Route { opener, .. } => {
            if let Some(o) = opener {
                collect_expr_defs(o, registry);
            }
        }
    }
}

/// Collect binding sites from a pattern. Variant constructors are references, not declarations;
/// their identities must come from local enum HIR, a carried imported enum export, or the builtin
/// identity namespace.
pub(super) fn collect_pattern_defs(
    pat: &radix_hir::HirPattern,
    registry: &mut FxHashSet<radix_types::DefId>,
) {
    match pat {
        radix_hir::HirPattern::Binding(def_id, _) | radix_hir::HirPattern::Alias(def_id, _, _) => {
            registry.insert(*def_id);
        }
        radix_hir::HirPattern::Variant(_, subpatterns) => {
            for pattern in subpatterns {
                collect_pattern_defs(pattern, registry);
            }
        }
        radix_hir::HirPattern::TypeTest { binding, .. }
        | radix_hir::HirPattern::Family { binding, .. } => {
            if let Some((def_id, _)) = binding {
                registry.insert(*def_id);
            }
        }
        radix_hir::HirPattern::Or(patterns) => {
            for pattern in patterns {
                collect_pattern_defs(pattern, registry);
            }
        }
        radix_hir::HirPattern::Literal(_)
        | radix_hir::HirPattern::NegatedLiteral(_)
        | radix_hir::HirPattern::Wildcard => {}
    }
    if let radix_hir::HirPattern::Alias(_, _, inner) = pat {
        collect_pattern_defs(inner, registry);
    }
    if let radix_hir::HirPattern::Variant(_, sub_patterns) = pat {
        for sp in sub_patterns {
            collect_pattern_defs(sp, registry);
        }
    }
}

/// Collect sparse `HirId` membership for all serialized consumer trees.
///
/// In addition to the main HIR module, test-hook bodies are serialized under
/// presentation and retain their own IDs for carried side-table references.
/// Counting nodes or using the largest observed allocation as a dense bound
/// would not prove that a referenced node actually survived lowering.
pub(super) fn collect_hir_registry(artifact: &HirArtifact) -> FxHashSet<radix_hir::HirId> {
    collect_hir_registry_for_hir(
        &artifact.hir,
        artifact
            .presentation
            .test_hooks
            .iter()
            .map(|hook| &hook.body),
        &artifact.presentation.authored_types,
    )
}
