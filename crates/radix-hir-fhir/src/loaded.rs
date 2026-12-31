//! In-memory reconstruction of unit-local arenas and neutral emission facts.
use crate::{HirArtifact, HirArtifactError, ProviderCarriageEntryWire, ProviderUnitWire};
use radix_lexer::Interner;
use radix_types::TypeTable;
use std::collections::BTreeMap;

/// A decoded unit with its type and symbol arenas rebuilt. Remaining metadata is retained
/// in its portable form and shares the same unit-local identities.
pub struct LoadedUnit {
    /// The validated artifact, with its original portable metadata.
    pub artifact: UnitMetadata,
    /// Rebuilt type arena, including checked generic calls and contract bindings.
    pub types: TypeTable,
    /// Rebuilt ordered symbol arena.
    pub interner: Interner,
    /// Rebuilt edge policy lookups.
    pub tensor_edge_policies: radix_hir::TensorEdgePolicyTable,
    /// Rebuilt runtime shape obligations and bounds proofs.
    pub shape_obligations: radix_hir::shape_obligations::ShapeObligationTable,
    /// Carried provider units, each with its own arenas.
    pub provider_units: BTreeMap<String, LoadedProviderEntry>,
    /// Function effect facts for emission.
    pub failable_facts: radix_hir::FailableFacts,
    /// Normalized CLI metadata for source emitters.
    pub cli_program: Option<radix_codegen_shared::cli_ir::CliProgram>,
    /// Display tokens from the analyzed locale.
    pub display_tokens: radix_runtime_contract::display_tokens::DisplayTokens,
}

/// Remaining validated portable records for the reconstructed arenas.
pub struct UnitMetadata {
    /// Carried schema version.
    pub schema_version: u32,
    /// Carried shape hash.
    pub shape_hash: u64,
    /// Carried source identity.
    pub source_identity: crate::SourceIdentity,
    /// Carried hir.
    pub hir: radix_hir::HirModule,
    /// Carried presentation.
    pub presentation: radix_hir::HirPresentation,
    /// Witness-dependent local obligations of this unit.
    pub local_constant_facts: Vec<crate::LocalConstantFactWire>,
    /// Carried cli program.
    pub cli_program: Option<crate::CliProgramWire>,
    /// Carried radix lanes.
    pub radix_lanes: Vec<crate::RadixLaneEntryWire>,
    /// Carried resolver.
    pub resolver: crate::ResolverSnapshot,
    /// Carried libraries.
    pub libraries: radix_hir::LibraryRegistry,
    /// Carried function facts.
    pub function_facts: crate::FunctionFactTableWire,
    /// Carried callable discipline.
    pub callable_discipline: Vec<crate::CallableDisciplineWire>,
    /// Carried resolved uses.
    pub resolved_uses: Vec<crate::ResolvedUseWire>,
    /// Carried analysis stamp.
    pub analysis_stamp: u64,
    /// Carried gpu builtins.
    pub gpu_builtins: Vec<(radix_types::DefId, crate::GpuBuiltinWire)>,
    /// Carried capability provenance.
    pub capability_provenance: crate::FunctionProvenanceTableWire,
    /// Carried kernel requirements.
    pub kernel_requirements: crate::KernelRequirementsWire,
    /// Carried kernel eligibility.
    pub kernel_eligibility: crate::KernelEligibilityWire,
    /// Carried display tokens.
    pub display_tokens: crate::DisplayTokensWire,
    /// Carried conversation constructor.
    pub conversation_constructor: Option<radix_types::DefId>,
    /// Carried discard binding exprs.
    pub discard_binding_exprs: Vec<radix_hir::HirId>,
    /// Carried deprecations.
    pub deprecations: radix_hir::HirDeprecationTable,
}

/// Remaining validated portable records for the reconstructed arenas.
pub struct ProviderMetadata {
    /// Carried conversation constructor.
    pub conversation_constructor: Option<radix_types::DefId>,
    /// Carried hir.
    pub hir: radix_hir::HirModule,
    /// Carried resolver.
    pub resolver: crate::ResolverSnapshot,
}

/// A carried provider or its original failure.
pub enum LoadedProviderEntry {
    /// A reconstructed provider.
    Unit(Box<LoadedProvider>),
    /// A retained provider-loading failure.
    Failed { message: String },
}

/// Provider-local arenas and portable metadata.
pub struct LoadedProvider {
    /// Portable provider snapshot.
    pub artifact: ProviderMetadata,
    /// Rebuilt type arena.
    pub types: TypeTable,
    /// Rebuilt symbol arena.
    pub interner: Interner,
    /// Rebuilt edge policies.
    pub tensor_edge_policies: radix_hir::TensorEdgePolicyTable,
    /// Rebuilt runtime shape obligations and bounds proofs.
    pub shape_obligations: radix_hir::shape_obligations::ShapeObligationTable,
    /// Lane metadata in the provider definition namespace.
    pub radix_lanes: Vec<crate::RadixLaneEntryWire>,
    /// Semantic helper proofs for the provider.
    pub kernel_eligibility: crate::KernelEligibilityWire,
    /// Nested carried providers.
    pub nested: BTreeMap<String, LoadedProviderEntry>,
    /// Marked local-constant admission facts in the provider's own arenas.
    pub local_constant_facts: Vec<crate::LocalConstantFactWire>,
}

/// Decode and reconstruct an S-expression unit, optionally preceded by `+++ sexp hir`.
/// A section header is accepted only on the first line; additional sections are rejected
/// by the underlying single-document codec.
pub fn load_sexp(text: &str) -> Result<LoadedUnit, HirArtifactError> {
    let text = text
        .strip_prefix("+++ sexp hir\r\n")
        .or_else(|| text.strip_prefix("+++ sexp hir\n"))
        .unwrap_or(text);
    reconstruct(crate::decode_sexp(text)?)
}

/// Reconstruct an artifact previously accepted by a codec or package integrity check.
/// Callers must validate all references and string-table uniqueness first.
pub fn reconstruct(artifact: HirArtifact) -> Result<LoadedUnit, HirArtifactError> {
    let HirArtifact {
        types,
        authored_wide_int,
        resolved_generic_calls,
        conversion_policy_verdicts,
        interner,
        tensor_edge_policies,
        provider_units,
        contract_roles,
        shape_obligations,
        schema_version,
        shape_hash,
        source_identity,
        portable_policy: _,
        hir,
        presentation,
        local_constant_facts,
        cli_program,
        radix_lanes,
        resolver,
        libraries,
        function_facts,
        callable_discipline,
        resolved_uses,
        analysis_stamp,
        gpu_builtins,
        capability_provenance,
        kernel_requirements,
        kernel_eligibility,
        display_tokens,
        conversation_constructor,
        discard_binding_exprs,
        deprecations,
    } = artifact;
    let mut types = rebuild_types(
        types,
        authored_wide_int,
        resolved_generic_calls,
        conversion_policy_verdicts,
    )?;
    restore_field_walk_origins(&hir, &mut types);
    types.ordering_contract = contract_roles.ordering;
    types.ordering_contract_bindings = contract_roles.ordering_bindings.into_iter().collect();
    types.closing_contract = contract_roles.closing;
    types.sinking_contract = contract_roles.sinking;
    types.sinking_contract_bindings = contract_roles.sinking_bindings.into_iter().collect();
    let interner = Interner::from_string_table(interner);
    let tensor_edge_policies = map_tensor_edge_policy_table(tensor_edge_policies);
    let provider_units = providers(provider_units)?;
    let shape_obligations = map_shape_obligations(shape_obligations);
    let failable_facts = map_failable_facts(&function_facts);
    let cli_ir = cli_program.clone().map(map_cli_program);
    let display = radix_runtime_contract::display_tokens::DisplayTokens {
        true_: display_tokens.true_.clone(),
        false_: display_tokens.false_.clone(),
        none: display_tokens.none.clone(),
        tuple: display_tokens.tuple.clone(),
    };
    let artifact = UnitMetadata {
        schema_version,
        shape_hash,
        source_identity,
        hir,
        presentation,
        local_constant_facts,
        cli_program,
        radix_lanes,
        resolver,
        libraries,
        function_facts,
        callable_discipline,
        resolved_uses,
        analysis_stamp,
        gpu_builtins,
        capability_provenance,
        kernel_requirements,
        kernel_eligibility,
        display_tokens,
        conversation_constructor,
        discard_binding_exprs,
        deprecations,
    };
    Ok(LoadedUnit {
        artifact,
        types,
        interner,
        tensor_edge_policies,
        provider_units,
        shape_obligations,
        failable_facts,
        cli_program: cli_ir,
        display_tokens: display,
    })
}

/// Concrete local field walks keep their original callee in the generic-call
/// row while the executable call points to the checked instance. Rebuild the
/// presentation lookup from this exact link, not from mangled names.
fn restore_field_walk_origins(hir: &radix_hir::HirModule, types: &mut TypeTable) {
    use handroll::{FxHashMap, FxHashSet};
    use radix_hir::visit::{HirVisitor, walk_expr};
    use radix_hir::{HirExpression, HirExpressionKind, HirId, HirItemKind};
    use radix_types::DefId;

    struct Origins<'a> {
        templates_by_call: FxHashMap<HirId, DefId>,
        instances: FxHashSet<DefId>,
        origins: &'a mut FxHashMap<DefId, DefId>,
    }
    impl HirVisitor for Origins<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Call(callee, _, _, _) = &expr.kind
                && let HirExpressionKind::Path(instance) = &callee.kind
                && self.instances.contains(instance)
                && let Some(template) = self.templates_by_call.get(&expr.id)
            {
                self.origins.insert(*instance, *template);
            }
            walk_expr(self, expr);
        }
    }
    let mut templates = FxHashSet::default();
    let mut instances = FxHashSet::default();
    for item in &hir.items {
        if let HirItemKind::Function(function) = &item.kind {
            if function.field_walk_template {
                templates.insert(item.def_id);
            }
            if function.field_walk_instance {
                instances.insert(item.def_id);
            }
        }
    }
    if instances.is_empty() || templates.is_empty() {
        return;
    }
    let templates_by_call = types
        .resolved_generic_calls
        .iter()
        .filter_map(|row| {
            let template = row.callee?;
            templates
                .contains(&template)
                .then_some((row.call_id?, template))
        })
        .collect();
    Origins {
        templates_by_call,
        instances,
        origins: &mut types.field_walk_instance_templates,
    }
    .visit_program(hir);
}

fn rebuild_types(
    mut snapshot: radix_types::TypeTableSnapshot,
    authored_wide_int: Option<crate::AuthoredWideIntWire>,
    resolved_generic_calls: Vec<radix_types::ResolvedGenericCall>,
    conversion_policy_verdicts: Vec<(radix_hir::HirId, u16)>,
) -> Result<TypeTable, HirArtifactError> {
    if let Some(record) = authored_wide_int {
        snapshot = snapshot.with_authored_wide_int(record.first);
    }
    let mut types = TypeTable::from_snapshot(snapshot).map_err(|detail| {
        HirArtifactError::MalformedSnapshot {
            kind: "types",
            detail,
        }
    })?;
    types.resolved_generic_calls = resolved_generic_calls;
    types.conversion_policy_verdicts = conversion_policy_verdicts
        .into_iter()
        .map(|(id, mask)| (id.0, mask))
        .collect();
    Ok(types)
}

fn providers(
    entries: BTreeMap<String, ProviderCarriageEntryWire>,
) -> Result<BTreeMap<String, LoadedProviderEntry>, HirArtifactError> {
    entries
        .into_iter()
        .map(|(path, entry)| {
            let entry = match entry {
                ProviderCarriageEntryWire::Failed { message } => {
                    LoadedProviderEntry::Failed { message }
                }
                ProviderCarriageEntryWire::Unit(artifact) => {
                    let ProviderUnitWire {
                        types,
                        authored_wide_int,
                        resolved_generic_calls,
                        conversion_policy_verdicts,
                        interner,
                        tensor_edge_policies,
                        nested,
                        hir,
                        resolver,
                        conversation_constructor,
                        shape_obligations,
                        radix_lanes,
                        kernel_eligibility,
                        local_constant_facts,
                    } = *artifact;
                    let types = rebuild_types(
                        types,
                        authored_wide_int,
                        resolved_generic_calls,
                        conversion_policy_verdicts,
                    )?;
                    let interner = Interner::from_string_table(interner);
                    let tensor_edge_policies = map_tensor_edge_policy_table(tensor_edge_policies);
                    let nested = providers(nested)?;
                    let shape_obligations = map_shape_obligations(shape_obligations);
                    let artifact = ProviderMetadata {
                        hir,
                        resolver,
                        conversation_constructor,
                    };
                    LoadedProviderEntry::Unit(Box::new(LoadedProvider {
                        artifact,
                        types,
                        interner,
                        tensor_edge_policies,
                        shape_obligations,
                        radix_lanes,
                        kernel_eligibility,
                        nested,
                        local_constant_facts,
                    }))
                }
            };
            Ok((path, entry))
        })
        .collect()
}
/// Retain builtin, custom-provider, and deferred policies as distinct carried decisions.
fn map_tensor_edge_policy(
    wire: crate::ResolvedTensorEdgePolicyWire,
) -> radix_hir::ResolvedTensorEdgePolicy {
    match wire {
        crate::ResolvedTensorEdgePolicyWire::Builtin(policy) => {
            radix_hir::ResolvedTensorEdgePolicy::Builtin(policy)
        }
        crate::ResolvedTensorEdgePolicyWire::Custom {
            policy_def,
            remap,
            transform,
        } => radix_hir::ResolvedTensorEdgePolicy::Custom {
            policy_def,
            remap,
            transform,
        },
        crate::ResolvedTensorEdgePolicyWire::Deferred { policy_type } => {
            radix_hir::ResolvedTensorEdgePolicy::Deferred { policy_type }
        }
    }
}

/// Keep shape and shift-expression identities in the artifact's original namespaces.
fn map_tensor_shift_context(wire: crate::TensorShiftContextWire) -> radix_hir::TensorShiftContext {
    radix_hir::TensorShiftContext {
        source_shape: wire.source_shape,
        shift_expression: wire.shift_expression,
    }
}

/// Rebuild policy lookups and provider requirements without rerunning policy selection.
/// The codec must already have validated referenced expressions, bindings, and types.
pub fn map_tensor_edge_policy_table(
    wire: crate::TensorEdgePolicyTableWire,
) -> radix_hir::TensorEdgePolicyTable {
    radix_hir::TensorEdgePolicyTable {
        calls: wire
            .calls
            .into_iter()
            .map(|row| (row.call, map_tensor_edge_policy(row.policy)))
            .collect(),
        shifted_expressions: wire.shifted_expressions.into_iter().collect(),
        shifted_view_expressions: wire
            .shifted_view_expressions
            .into_iter()
            .map(|(id, context)| (id, map_tensor_shift_context(context)))
            .collect(),
        shifted_bindings: wire.shifted_bindings.into_iter().collect(),
        shifted_view_bindings: wire
            .shifted_view_bindings
            .into_iter()
            .map(|(id, context)| (id, map_tensor_shift_context(context)))
            .collect(),
        limes_contexts: wire
            .limes_contexts
            .into_iter()
            .map(|(id, context)| (id, map_tensor_shift_context(context)))
            .collect(),
        function_requirements: wire
            .function_requirements
            .into_iter()
            .map(|row| {
                (
                    row.function,
                    row.requirements
                        .into_iter()
                        .map(|requirement| radix_hir::TensorEdgePolicyRequirement {
                            policy_type: requirement.policy_type,
                            element_type: requirement.element_type,
                            rank: requirement.rank,
                        })
                        .collect(),
                )
            })
            .collect(),
        provider_impls: wire
            .provider_impls
            .into_iter()
            .map(|provider| radix_hir::TensorEdgePolicyProviderImpl {
                policy_type: provider.policy_type,
                element_type: provider.element_type,
                rank: provider.rank,
                policy: map_tensor_edge_policy(provider.policy),
            })
            .collect(),
        ordo_order: radix_hir::OrdoOrderTable {
            comparisons: wire
                .ordo_order
                .into_iter()
                .map(|row| (row.lhs, row.rows))
                .collect(),
        },
        word_routes: wire
            .word_routes
            .into_iter()
            .map(|row| (row.site, row.route))
            .collect(),
    }
}

/// Rebuild call, function, store, and size-binding lookups together with proven index sites.
/// Shape relations remain runtime obligations, not proofs of equality; only `proven_indexes`
/// carries the producer's bounds proofs. No relation is discharged and no bounds proof is
/// recomputed during loading. The consumer must retain the matching HIR and index arena.
pub fn map_shape_obligations(
    wire: crate::ShapeObligationTableWire,
) -> radix_hir::shape_obligations::ShapeObligationTable {
    let map_relations = |relations: Vec<crate::ShapeRelationWire>| {
        relations
            .into_iter()
            .map(|relation| radix_hir::shape_obligations::ShapeRelation {
                left: relation.left,
                right: relation.right,
                span: relation.span,
                boundary: match relation.boundary {
                    crate::ShapeRelationBoundaryWire::Call => {
                        radix_hir::shape_obligations::ShapeRelationBoundary::Call
                    }
                    crate::ShapeRelationBoundaryWire::FunctionEntry => {
                        radix_hir::shape_obligations::ShapeRelationBoundary::FunctionEntry
                    }
                    crate::ShapeRelationBoundaryWire::FunctionReturn => {
                        radix_hir::shape_obligations::ShapeRelationBoundary::FunctionReturn
                    }
                    crate::ShapeRelationBoundaryWire::Store => {
                        radix_hir::shape_obligations::ShapeRelationBoundary::Store
                    }
                },
            })
            .collect()
    };
    let map_bindings = |bindings: Vec<crate::RuntimeSizeBindingWire>| {
        bindings
            .into_iter()
            .map(|binding| radix_hir::shape_obligations::RuntimeSizeBinding {
                parameter: binding.parameter,
                witness: binding.witness,
                span: binding.span,
            })
            .collect()
    };
    radix_hir::shape_obligations::ShapeObligationTable {
        calls: wire
            .calls
            .into_iter()
            .map(|entry| (entry.call, map_relations(entry.relations)))
            .collect(),
        call_size_bindings: wire
            .call_size_bindings
            .into_iter()
            .map(|entry| (entry.call, map_bindings(entry.bindings)))
            .collect(),
        functions: wire
            .functions
            .into_iter()
            .map(|entry| (entry.function, map_relations(entry.relations)))
            .collect(),
        stores: wire
            .stores
            .into_iter()
            .map(|entry| (entry.initializer, map_relations(entry.relations)))
            .collect(),
        function_size_bindings: wire
            .function_size_bindings
            .into_iter()
            .map(|entry| (entry.function, map_bindings(entry.bindings)))
            .collect(),
        proven_indexes: wire.proven_indexes.into_iter().collect(),
        proven_slices: wire.proven_slices.into_iter().collect(),
        proven_ats: wire.proven_ats.into_iter().collect(),
        suffix_slices: wire.suffix_slices.into_iter().collect(),
        exact_host_exprs: Default::default(),
        exact_host_locals: Default::default(),
        point_membership_checks: Default::default(),
        field_accesses: Default::default(),
        field_lane_proofs: Default::default(),
    }
}

/// Project the recorded function rows to the common HIR emitter fact carrier.
pub fn map_failable_facts(wire: &crate::FunctionFactTableWire) -> radix_hir::FailableFacts {
    let mut facts = radix_hir::FailableFacts::default();
    for (id, row) in &wire.entries {
        if row.may_fail {
            facts.failable.insert(*id);
        }
        if row.is_async {
            facts.async_defs.insert(*id);
        }
        if let Some(ty) = row.err_ty {
            facts.err_tys.insert(*id, ty);
        }
    }
    facts
}

/// Restore the validated CLI contract without reanalyzing source declarations.
///
/// CLI record spans are not carried by these wire rows, so commands, options, and operands receive
/// default spans. Binding IDs and symbols still refer to this artifact's reconstructed arenas.
pub fn map_cli_program(wire: crate::CliProgramWire) -> radix_codegen_shared::cli_ir::CliProgram {
    use crate::{
        CliCommandWire, CliDefaultWire, CliExitWire, CliModeWire, CliOperandWire, CliOptionWire,
        CliTypeWire,
    };

    /// Preserve non-CLI, single-command, and subcommand modes as separate dispatch postures.
    fn map_cli_mode(w: &CliModeWire) -> radix_codegen_shared::cli_ir::CliMode {
        match w {
            CliModeWire::NotCli => radix_codegen_shared::cli_ir::CliMode::NotCli,
            CliModeWire::SingleCommand => radix_codegen_shared::cli_ir::CliMode::SingleCommand,
            CliModeWire::Subcommand => radix_codegen_shared::cli_ir::CliMode::Subcommand,
        }
    }

    /// Retain the argument parser's stored category, including the explicit unknown category.
    fn map_cli_type(w: &CliTypeWire) -> radix_codegen_shared::cli_ir::CliType {
        match w {
            CliTypeWire::Textus => radix_codegen_shared::cli_ir::CliType::Text,
            CliTypeWire::Numerus => radix_codegen_shared::cli_ir::CliType::Int,
            CliTypeWire::Fractus => radix_codegen_shared::cli_ir::CliType::Float,
            CliTypeWire::Bivalens => radix_codegen_shared::cli_ir::CliType::Bool,
            CliTypeWire::Octeti => radix_codegen_shared::cli_ir::CliType::Bytes,
            CliTypeWire::Ignotum => radix_codegen_shared::cli_ir::CliType::Unknown,
            CliTypeWire::ListaTextus => radix_codegen_shared::cli_ir::CliType::TextList,
            CliTypeWire::ListaNumerus => radix_codegen_shared::cli_ir::CliType::IntList,
        }
    }

    /// Keep typed default values; do not parse their display spelling a second time.
    fn map_cli_default(w: CliDefaultWire) -> radix_codegen_shared::cli_ir::CliDefault {
        match w {
            CliDefaultWire::Text(s) => radix_codegen_shared::cli_ir::CliDefault::Text(s),
            CliDefaultWire::Integer(i) => radix_codegen_shared::cli_ir::CliDefault::Integer(i),
            CliDefaultWire::Float(f) => radix_codegen_shared::cli_ir::CliDefault::Float(f),
            CliDefaultWire::Bool(b) => radix_codegen_shared::cli_ir::CliDefault::Bool(b),
            CliDefaultWire::Nil => radix_codegen_shared::cli_ir::CliDefault::Nil,
            CliDefaultWire::Expr(s) => radix_codegen_shared::cli_ir::CliDefault::Expr(s),
        }
    }

    /// Preserve literal, binding, and field-based exit selections, including unsupported form.
    fn map_cli_exit(w: CliExitWire) -> radix_codegen_shared::cli_ir::CliExit {
        match w {
            CliExitWire::Fixed(i) => radix_codegen_shared::cli_ir::CliExit::Fixed(i),
            CliExitWire::Binding(s) => radix_codegen_shared::cli_ir::CliExit::Binding(s),
            CliExitWire::Field { object, field } => {
                radix_codegen_shared::cli_ir::CliExit::Field { object, field }
            }
            CliExitWire::Unsupported => radix_codegen_shared::cli_ir::CliExit::Unsupported,
        }
    }

    /// Rebuild one option without manufacturing source coordinates absent from the wire.
    /// Optional names, descriptions, and defaults retain their stored absence.
    fn map_cli_option(w: CliOptionWire) -> radix_codegen_shared::cli_ir::CliOption {
        radix_codegen_shared::cli_ir::CliOption {
            binding: w.binding,
            binding_symbol: w.binding_symbol,
            ty: map_cli_type(&w.ty),
            short: w.short,
            long: w.long,
            description: w.description,
            global: w.global,
            default: w.default.map(map_cli_default),
            flag: w.is_flag,
            span: radix_lexer::Span::default(),
        }
    }

    /// Restore positional/rest argument posture and defaults with a sentinel default span.
    fn map_cli_operand(w: CliOperandWire) -> radix_codegen_shared::cli_ir::CliOperand {
        radix_codegen_shared::cli_ir::CliOperand {
            binding: w.binding,
            binding_symbol: w.binding_symbol,
            ty: map_cli_type(&w.ty),
            rest: w.is_rest,
            description: w.description,
            global: w.global,
            default: w.default.map(map_cli_default),
            span: radix_lexer::Span::default(),
        }
    }

    /// Retain command paths, aliases, binding identities, and argument order without discovery.
    fn map_cli_command(w: CliCommandWire) -> radix_codegen_shared::cli_ir::CliCommand {
        radix_codegen_shared::cli_ir::CliCommand {
            path: w.path,
            module_path: w.module_path,
            function: w.function,
            function_symbol: w.function_symbol,
            args_binding: w.args_binding,
            aliases: w.aliases,
            description: w.description,
            options: w.options.into_iter().map(map_cli_option).collect(),
            operands: w.operands.into_iter().map(map_cli_operand).collect(),
            span: radix_lexer::Span::default(),
        }
    }

    radix_codegen_shared::cli_ir::CliProgram {
        name: wire.name,
        entry_args: wire.entry_args,
        mode: map_cli_mode(&wire.mode),
        version: wire.version,
        description: wire.description,
        global_options: wire
            .global_options
            .into_iter()
            .map(map_cli_option)
            .collect(),
        global_operands: wire
            .global_operands
            .into_iter()
            .map(map_cli_operand)
            .collect(),
        options: wire.options.into_iter().map(map_cli_option).collect(),
        operands: wire.operands.into_iter().map(map_cli_operand).collect(),
        commands: wire.commands.into_iter().map(map_cli_command).collect(),
        exit: wire.exit.map(map_cli_exit),
    }
}

#[cfg(test)]
#[path = "loaded_test.rs"]
mod tests;
