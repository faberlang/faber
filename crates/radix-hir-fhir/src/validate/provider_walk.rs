use super::*;

// The implicit console has no import item. Carried units omit the root
// library registry, so require a unique synthetic namespace declaration
// and its own console interface. Do not admit arbitrary module references.
pub(super) fn register_implicit_console(
    provider: &crate::artifact::ProviderUnitWire,
    registry: &mut FxHashSet<radix_types::DefId>,
) -> Result<(), HirArtifactError> {
    let mut bindings = provider
        .resolver
        .module_bindings
        .iter()
        .filter(|(_, name)| {
            provider.interner.get(name.0 as usize).map(String::as_str)
                == Some("norma:console#deprecated-io")
        });
    let Some((id, symbol)) = bindings.next() else {
        return Ok(());
    };
    if bindings.next().is_some() {
        return Err(HirArtifactError::MalformedSnapshot {
            kind: "module bindings",
            detail: "duplicate implicit console namespace".to_owned(),
        });
    }
    // Standalone and package loaders encode the same library with
    // different provider coordinates.
    let declared = provider
        .resolver
        .file_interfaces
        .iter()
        .any(|(name, interface)| {
            name == symbol
                && interface.identity.as_ref().is_some_and(|identity| {
                    matches!(
                        (identity.provider.as_str(), identity.package.as_deref()),
                        ("norma", None) | ("package", Some("norma"))
                    ) && identity.module_path == ["console"]
                })
        });
    if declared {
        registry.insert(*id);
    }
    Ok(())
}

/// Recurse into embedded provider units with fresh local checking contexts.
///
/// Each unit supplies its own snapshots, resolver, HIR, generic calls, and
/// shape/policy facts; consumer arena lengths cannot validate these references.
/// `Failed` markers carry no unit to inspect and are skipped without turning
/// that recorded provider failure into an error from this integrity walk.
/// Map keys and failure messages are opaque strings, not resolved import paths
/// or evidence that a provider can be loaded or executed.
/// Providers have no presentation sidecar or consumer-only top-level tables.
/// Their definition registry is built from that provider's HIR and resolver
/// with an empty library registry; unlike the root registry, it is not extended
/// with definitions from nested providers. Nested units are then checked in
/// turn, and a failure in any unit aborts the enclosing artifact's validation.
pub(super) fn validate_nested_providers(
    units: &std::collections::BTreeMap<String, crate::artifact::ProviderCarriageEntryWire>,
) -> Result<(), HirArtifactError> {
    use crate::artifact::ProviderCarriageEntryWire;

    for entry in units.values() {
        let ProviderCarriageEntryWire::Unit(provider) = entry else {
            continue;
        };
        let provider = provider.as_ref();
        let libraries = radix_hir::LibraryRegistry::default();
        let mut def_registry =
            collect_def_registry_for_parts(&provider.hir, &libraries, &provider.resolver);
        def_registry.extend(
            provider
                .radix_lanes
                .iter()
                .filter_map(|lane| lane.backward.as_ref().map(|b| b.companion_def_id)),
        );
        register_implicit_console(provider, &mut def_registry)?;
        register_assoc_size_paths(&provider.types, &mut def_registry, &provider.interner)?;
        let hir_registry = collect_hir_registry_for_hir(&provider.hir, std::iter::empty(), &[]);
        let variant_registry = collect_variant_registry(&provider.hir, &provider.resolver);
        let checks = IntegrityChecks {
            hir: &provider.hir,
            types: provider.types.types(),
            def_registry: &def_registry,
            variant_registry: &variant_registry,
            hir_registry: &hir_registry,
            type_count: provider.types.type_count(),
            interner_len: provider.interner.len(),
            index_count: provider.types.indices().len(),
            external_defs: None,
            allow_unresolved_family_patterns: std::cell::Cell::new(false),
        };
        validate_interner(&provider.interner)?;
        validate_type_chains(&provider.types)?;
        validate_items(&provider.hir.items, &checks)?;
        if let Some(entry) = &provider.hir.entry {
            validate_block(entry, &checks)?;
        }
        for annotation in &provider.hir.entry_annotations {
            validate_annotation(annotation, &checks)?;
        }
        if let Some(name) = provider.hir.entry_args_name {
            checks.check_symbol(name)?;
        }
        for ty in provider.types.types() {
            validate_type(ty, &checks)?;
        }
        validate_indices(&provider.types, &checks)?;
        if let Some(def_id) = provider.conversation_constructor {
            checks.check_def(def_id)?;
            if !provider
                .types
                .types()
                .iter()
                .any(|ty| matches!(ty, radix_types::Type::Struct(def) if *def == def_id))
            {
                return Err(HirArtifactError::InvalidPresentation {
                    issue: "conversation_constructor_not_carrier",
                    anchor: def_id.0,
                });
            }
        }
        validate_resolver(&provider.resolver, &checks)?;
        validate_generic_calls(&provider.resolved_generic_calls, &checks)?;
        crate::conversion_policy::validate(&provider.hir, &provider.conversion_policy_verdicts)?;
        validate_tensor_edge_policy_ids(&provider.tensor_edge_policies, &checks)?;
        validate_shape_obligation_table(&provider.shape_obligations, &checks)?;
        for entry in &provider.radix_lanes {
            checks.check_def(entry.def_id)?;
            if let Some(backward) = &entry.backward {
                checks.check_symbol(backward.companion_name)?;
                checks.check_companion_def(backward.companion_def_id)?;
                if let Some(saved) = &backward.forward_saved {
                    checks.check_symbol(saved.companion_name)?;
                    checks.check_companion_def(saved.companion_def_id)?;
                    checks.check_companion_def(saved.saves_def_id)?;
                    if let Some(saves_type) = saved.saves_type {
                        checks.check_symbol(saves_type)?;
                    }
                }
            }
        }
        validate_kernel_eligibility(&provider.hir, &provider.kernel_eligibility, &checks)?;
        validate_local_constant_facts(&provider.hir, &provider.local_constant_facts)?;
        validate_nested_providers(&provider.nested)?;
    }
    Ok(())
}

/// Validate the identities and dependency edges of each carried template closure.
pub(super) fn validate_local_constant_facts(
    hir: &radix_hir::HirModule,
    facts: &[crate::artifact::LocalConstantFactWire],
) -> Result<(), HirArtifactError> {
    use radix_hir::visit::HirVisitor;
    use radix_hir::{HirExpression, HirExpressionKind, HirItemKind, HirTypeParamConstraint};
    use radix_types::DefId;
    if facts.is_empty() {
        return Ok(());
    }
    let malformed = |detail: String| HirArtifactError::MalformedSnapshot {
        kind: "local constant facts",
        detail,
    };
    #[derive(Default)]
    struct Reads(FxHashSet<DefId>);
    impl HirVisitor for Reads {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Path(def) = expr.kind {
                self.0.insert(def);
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    #[derive(Default)]
    struct Initialized(FxHashMap<DefId, FxHashSet<DefId>>);
    impl HirVisitor for Initialized {
        fn visit_local(&mut self, local: &radix_hir::HirLocal) {
            if let Some(init) = &local.init
                && local.ty.is_some()
            {
                let mut reads = Reads::default();
                reads.visit_expr(init);
                self.0.insert(local.def_id, reads.0);
            }
            radix_hir::visit::walk_local(self, local);
        }
    }
    let owners: FxHashSet<_> = facts.iter().map(|fact| fact.owner).collect();
    let mut initialized = FxHashMap::default();
    for item in &hir.items {
        if owners.contains(&item.def_id)
            && let HirItemKind::Function(function) = &item.kind
            && function.type_params.iter().any(|param| {
                matches!(
                    param.constraint,
                    HirTypeParamConstraint::Signed
                        | HirTypeParamConstraint::Unsigned
                        | HirTypeParamConstraint::Float
                )
            })
        {
            let mut locals = Initialized::default();
            locals.visit_function(function);
            initialized.insert(item.def_id, locals.0);
        }
    }
    let mut marked = FxHashMap::default();
    for fact in facts {
        if marked.insert(fact.local, fact.owner).is_some() {
            return Err(malformed(format!(
                "duplicate local DefId({})",
                fact.local.0
            )));
        }
        if !initialized
            .get(&fact.owner)
            .is_some_and(|locals| locals.contains_key(&fact.local))
        {
            return Err(malformed(format!(
                "local DefId({}) is not an initialized local of template DefId({})",
                fact.local.0, fact.owner.0,
            )));
        }
    }
    for fact in facts {
        let reads = &initialized[&fact.owner][&fact.local];
        let mut listed = FxHashSet::default();
        for dependency in &fact.dependencies {
            if marked.get(dependency) != Some(&fact.owner) {
                return Err(malformed(format!(
                    "dependency DefId({}) is not a marked local of owner DefId({})",
                    dependency.0, fact.owner.0,
                )));
            }
            if !reads.contains(dependency) || !listed.insert(*dependency) {
                return Err(malformed(format!(
                    "spurious or duplicate dependency of local DefId({})",
                    fact.local.0
                )));
            }
        }
        if reads
            .iter()
            .any(|def| marked.get(def) == Some(&fact.owner) && !listed.contains(def))
        {
            return Err(malformed(format!(
                "missing dependency of local DefId({})",
                fact.local.0
            )));
        }
    }
    Ok(())
}

/// Check the serialized resolver subset, not resolution or namespace lookup.
///
/// Imported nominal exports supply registry identities; conversion rows merely
/// reference existing functions. `fn_def_id == None` adds no function-reference
/// check; both source and destination types are still checked. Qualified-name
/// strings are not re-resolved, and list order/duplicate keys are not checked.
/// Namespace-export binding keys are checked, but their member-symbol lists
/// and the ambiguous-imported-nominal name list are not inspected.
/// Unserialized resolver state is rebuilt by the module driver.
pub(super) fn validate_resolver(
    resolver: &crate::artifact::ResolverSnapshot,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    for (sym, members) in &resolver.namespace_exports {
        checks.check_symbol(*sym)?;
        for member in members {
            checks.check_symbol(*member)?;
        }
    }
    for (sym, iface) in &resolver.file_interfaces {
        checks.check_symbol(*sym)?;
        validate_file_interface_snapshot(iface, checks)?;
    }
    for sym in &resolver.used_namespaces {
        checks.check_symbol(*sym)?;
    }
    for (def_id, _) in &resolver.selective_shader_contract_roles {
        checks.check_def(*def_id)?;
    }
    for (def_id, sym) in &resolver.module_bindings {
        checks.check_def(*def_id)?;
        checks.check_symbol(*sym)?;
    }
    for ((_, sym), ty) in &resolver.imported_nominal_types {
        checks.check_symbol(*sym)?;
        checks.check_type(*ty)?;
    }
    for (_, sym) in &resolver.ambiguous_imported_nominal_types {
        checks.check_symbol(*sym)?;
    }
    for row in &resolver.conversion_rows {
        if let Some(fn_def_id) = row.fn_def_id {
            checks.check_def(fn_def_id)?;
        }
        checks.check_type(row.source)?;
        checks.check_type(row.destination)?;
    }

    Ok(())
}

/// Check immediate extent-expression edges and runtime source identities.
///
/// Positional parameter/argument sources contain no checked arena references.
/// Binding/expression sources use sparse membership; field paths use symbols.
/// `Literal`, `Infer`, and `Unspecified` add no references and are accepted;
/// this is not a requirement that every extent be solved before transport.
/// No extent arithmetic, axis-range, or index-graph acyclicity is proved here.
pub(super) fn validate_indices(
    types: &radix_types::TypeTableSnapshot,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    for index in types.indices() {
        match index {
            radix_types::IndexExpr::Tuple(children) => {
                for child in children {
                    checks.check_index(*child)?;
                }
            }
            radix_types::IndexExpr::Param(symbol) => checks.check_symbol(*symbol)?,
            radix_types::IndexExpr::Affine { base, .. }
            | radix_types::IndexExpr::Scale { base, .. } => checks.check_index(*base)?,
            radix_types::IndexExpr::Add { lhs, rhs }
            | radix_types::IndexExpr::Subtract { lhs, rhs } => {
                checks.check_index(*lhs)?;
                checks.check_index(*rhs)?;
            }
            radix_types::IndexExpr::Divide { numerator, .. } => {
                checks.check_index(*numerator)?;
            }
            radix_types::IndexExpr::Runtime(source) => match source {
                radix_types::RuntimeExtentId::ScalarBinding(binding)
                | radix_types::RuntimeExtentId::TensorBindingElementAxis { binding, .. }
                | radix_types::RuntimeExtentId::TensorBindingAxis { binding, .. } => {
                    checks.check_def(*binding)?;
                }
                radix_types::RuntimeExtentId::TensorFieldAxis {
                    binding, fields, ..
                } => {
                    checks.check_def(*binding)?;
                    for field in fields {
                        checks.check_symbol(*field)?;
                    }
                }
                radix_types::RuntimeExtentId::FunctionParameterFieldAxis { fields, .. }
                | radix_types::RuntimeExtentId::CallArgumentFieldAxis { fields, .. } => {
                    for field in fields {
                        checks.check_symbol(*field)?;
                    }
                }
                radix_types::RuntimeExtentId::ExpressionFieldAxis {
                    expression, fields, ..
                } => {
                    checks.check_hir(radix_hir::HirId(*expression))?;
                    for field in fields {
                        checks.check_symbol(*field)?;
                    }
                }
                radix_types::RuntimeExtentId::ScalarExpression { expression }
                | radix_types::RuntimeExtentId::ExpressionAxis { expression, .. } => {
                    checks.check_hir(radix_hir::HirId(*expression))?;
                }
                radix_types::RuntimeExtentId::ScalarParameter { .. }
                | radix_types::RuntimeExtentId::CallArgumentAxis { .. }
                | radix_types::RuntimeExtentId::CallArgumentElementAxis { .. }
                | radix_types::RuntimeExtentId::FunctionParameterElementAxis { .. }
                | radix_types::RuntimeExtentId::FunctionParameterAxis { .. } => {}
            },
            radix_types::IndexExpr::Literal(_)
            | radix_types::IndexExpr::LengthRange { .. }
            | radix_types::IndexExpr::Infer(_)
            | radix_types::IndexExpr::Unspecified => {}
        }
    }

    Ok(())
}

/// Check generic binding names, kind-tagged type/size witnesses, and the
/// recorded call identity.
///
/// A row's `call_id` must name a node of this artifact's HIR tree, so a row
/// cannot point at a call site the decoded unit does not contain. A row
/// without an id (written before ids were recorded) is skipped rather than
/// refused. The optional callee identity, call span, binding order, and
/// duplicate rows are not checked here; empty bindings need no arena data.
pub(super) fn validate_generic_calls(
    calls: &[radix_types::ResolvedGenericCall],
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    for row in calls {
        if let Some(call_id) = row.call_id {
            checks.check_hir(call_id)?;
        }
        for binding in &row.bindings {
            checks.check_symbol(binding.name)?;
            match binding.witness {
                radix_types::GenericWitness::Type(ty) => checks.check_type(ty)?,
                radix_types::GenericWitness::Size(xi) => checks.check_index(xi)?,
                radix_types::GenericWitness::Policy(
                    radix_types::GenericPolicyArg::Policy(sym)
                    | radix_types::GenericPolicyArg::Param(sym),
                ) => checks.check_symbol(sym)?,
                // An unsolved `via _` hole must never reach a serialized call.
                radix_types::GenericWitness::Policy(radix_types::GenericPolicyArg::Infer(_)) => {
                    return Err(HirArtifactError::MalformedSnapshot {
                        kind: "generic calls",
                        detail: "unsolved policy hole in generic call witness".to_owned(),
                    });
                }
            }
        }
    }

    Ok(())
}
