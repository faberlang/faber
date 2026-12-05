//! Rebuild one analyzed module and its companion arenas from FHIR bytes.
//!
//! `load_fhir` delegates schema-version, wire-shape, and referential-integrity gates to
//! [`radix_hir_fhir::decode`], then reconstructs runtime lookup structures. The package loader uses
//! the same reconstruction path after validating its envelope. Snapshot construction is the inverse
//! adapter in [`crate::hir::serialize`]; format definitions and codecs remain in `radix_hir_fhir`.
//!
//! Numeric identities retain their unit-local meaning: the ordered string table, type snapshot,
//! resolver snapshot, HIR, presentation, and analysis side tables must describe the same unit.
//! Reconstruction restores cached lookups and carried facts without parsing, resolving, inferring,
//! or reading provider source. Diagnostic vectors are not persisted; annotation contracts and
//! qualified identities start at their defaults. Graphics-source facts are derived again from the
//! reconstructed HIR, type table, and interner because their source annotations and contract calls
//! are all carried by that unit. Package import identities and embedded inputs are not restored
//! here. The resolver restores only its emission-facing snapshot, not lexical scopes, ordinary
//! symbol metadata, or builtin registrations; it must not be reused for new source resolution or
//! definition allocation.
//!
//! Codec acceptance is a structural boundary, not proof of successful semantic analysis: recovery
//! expressions and missing optional expression types can pass it. Producers remain responsible
//! for supplying analyzed state, and the persisted analysis stamp is a run label, not a proof or
//! source-content hash. Loading is not a fresh target-admission certificate.
//!
//! Decode or snapshot failures return `HirArtifactError`, with no partially returned module.
//! Work is in memory only: nested provider units receive new shared containers, but no file is
//! opened, process launched, or diagnostic emitted. The driver can then lend the reconstructed
//! analyzed carrier to codegen or MIR lowering under the selected target's own gates.

use crate::driver::AnalyzedModule;
use crate::driver::GraphicsSourceFacts;
use crate::semantic::{
    AnnotationContractMetadata, CaptureFact, CaptureMode, FunctionFact, FunctionFactTable, FunctionProvenanceTable,
    QualifiedIdentityTable, ResolvedUse, ResolvedUseIndex, ResolvedUseKey, ResolvedUseKind, Resolver,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir_fhir::{
    CaptureFactWire, CaptureModeWire, CliProgramWire, FunctionFactTableWire, FunctionFactWire, GpuBuiltinWire,
    HirArtifactError, RadixLaneWire, ResolvedUseKeyWire, ResolvedUseKindWire, ResolvedUseWire,
};
use radix_lexer::Interner;
use radix_types::TypeTable;
use std::collections::BTreeMap;

// ---------------------------------------------------------------------------
// Wire-to-live mappings preserve identities; they do not repeat semantic analysis.
// ---------------------------------------------------------------------------

/// Preserve the kernel builtin identity without deriving it again from an annotation spelling.
fn map_gpu_builtin(wire: GpuBuiltinWire) -> radix_types::MirKernelBuiltin {
    match wire {
        GpuBuiltinWire::GlobalInvocationX => radix_types::MirKernelBuiltin::GlobalInvocationX,
        GpuBuiltinWire::GlobalInvocationY => radix_types::MirKernelBuiltin::GlobalInvocationY,
        GpuBuiltinWire::GlobalInvocationZ => radix_types::MirKernelBuiltin::GlobalInvocationZ,
        GpuBuiltinWire::GlobalInvocationId => radix_types::MirKernelBuiltin::GlobalInvocationId,
        GpuBuiltinWire::WorkgroupIdX => radix_types::MirKernelBuiltin::WorkgroupIdX,
        GpuBuiltinWire::WorkgroupIdY => radix_types::MirKernelBuiltin::WorkgroupIdY,
        GpuBuiltinWire::WorkgroupIdZ => radix_types::MirKernelBuiltin::WorkgroupIdZ,
        GpuBuiltinWire::WorkgroupId => radix_types::MirKernelBuiltin::WorkgroupId,
        GpuBuiltinWire::LocalInvocationIdX => radix_types::MirKernelBuiltin::LocalInvocationIdX,
        GpuBuiltinWire::LocalInvocationIdY => radix_types::MirKernelBuiltin::LocalInvocationIdY,
        GpuBuiltinWire::LocalInvocationIdZ => radix_types::MirKernelBuiltin::LocalInvocationIdZ,
        GpuBuiltinWire::LocalInvocationId => radix_types::MirKernelBuiltin::LocalInvocationId,
        GpuBuiltinWire::WorkgroupSizeX => radix_types::MirKernelBuiltin::WorkgroupSizeX,
        GpuBuiltinWire::WorkgroupSizeY => radix_types::MirKernelBuiltin::WorkgroupSizeY,
        GpuBuiltinWire::WorkgroupSizeZ => radix_types::MirKernelBuiltin::WorkgroupSizeZ,
    }
}

/// Retain builtin, custom-provider, and deferred policies as distinct carried decisions.
fn map_tensor_edge_policy(wire: radix_hir_fhir::ResolvedTensorEdgePolicyWire) -> radix_hir::ResolvedTensorEdgePolicy {
    match wire {
        radix_hir_fhir::ResolvedTensorEdgePolicyWire::Builtin(policy) => {
            radix_hir::ResolvedTensorEdgePolicy::Builtin(policy)
        }
        radix_hir_fhir::ResolvedTensorEdgePolicyWire::Custom { policy_def, remap, transform } => {
            radix_hir::ResolvedTensorEdgePolicy::Custom { policy_def, remap, transform }
        }
        radix_hir_fhir::ResolvedTensorEdgePolicyWire::Deferred { policy_type } => {
            radix_hir::ResolvedTensorEdgePolicy::Deferred { policy_type }
        }
    }
}

/// Keep shape and shift-expression identities in the artifact's original namespaces.
fn map_tensor_shift_context(wire: radix_hir_fhir::TensorShiftContextWire) -> radix_hir::TensorShiftContext {
    radix_hir::TensorShiftContext { source_shape: wire.source_shape, shift_expression: wire.shift_expression }
}

/// Rebuild policy lookups and provider requirements without rerunning policy selection.
/// The codec must already have validated referenced expressions, bindings, and types.
fn map_tensor_edge_policy_table(wire: radix_hir_fhir::TensorEdgePolicyTableWire) -> radix_hir::TensorEdgePolicyTable {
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

/// Keep local definition keys distinct from portable import identities.
fn map_resolved_use_key(wire: ResolvedUseKeyWire) -> ResolvedUseKey {
    match wire {
        ResolvedUseKeyWire::Local(def_id) => ResolvedUseKey::Local(def_id),
        ResolvedUseKeyWire::Portable(key) => ResolvedUseKey::Portable(key),
    }
}

/// Preserve the recorded use category rather than rediscovering it by walking HIR.
fn map_resolved_use_kind(wire: ResolvedUseKindWire) -> ResolvedUseKind {
    match wire {
        ResolvedUseKindWire::Path => ResolvedUseKind::Path,
        ResolvedUseKindWire::Call => ResolvedUseKind::Call,
        ResolvedUseKindWire::MethodCall => ResolvedUseKind::MethodCall,
        ResolvedUseKindWire::TypeRef => ResolvedUseKind::TypeRef,
        ResolvedUseKindWire::ImportBinding => ResolvedUseKind::ImportBinding,
    }
}

/// Carry the enclosing and local identities with the resolved import/definition key.
fn map_resolved_use(wire: ResolvedUseWire) -> ResolvedUse {
    ResolvedUse {
        key: map_resolved_use_key(wire.key),
        kind: map_resolved_use_kind(wire.kind),
        enclosing: wire.enclosing,
        local: wire.local,
    }
}

/// Preserve read, mutation, and consumption as distinct capture facts.
fn map_capture_mode(wire: CaptureModeWire) -> CaptureMode {
    match wire {
        CaptureModeWire::Read => CaptureMode::Read,
        CaptureModeWire::Mutate => CaptureMode::Mutate,
        CaptureModeWire::Consume => CaptureMode::Consume,
    }
}

/// Pair a capture mode with its unchanged unit-local definition identity.
fn map_capture_fact(wire: &CaptureFactWire) -> CaptureFact {
    CaptureFact { def_id: wire.def_id, mode: map_capture_mode(wire.mode) }
}

/// Rebuild set/map lookups while retaining failure, posture, capture, and alternate-exit facts.
fn map_function_fact(wire: FunctionFactWire) -> FunctionFact {
    FunctionFact {
        direct_failure: wire.has_direct_failure,
        may_fail: wire.may_fail,
        is_async: wire.is_async,
        is_generator: wire.is_generator,
        requires_await: wire.requires_await,
        call_edges: wire.call_edges.into_iter().collect::<FxHashSet<_>>(),
        captures: wire.captures.iter().map(map_capture_fact).collect(),
        param_modes: wire.param_modes.into_iter().collect::<FxHashMap<_, _>>(),
        err_ty: wire.err_ty,
    }
}

/// Rebuild per-definition facts and the optional module-entry fact from the same snapshot.
fn map_function_fact_table(wire: FunctionFactTableWire) -> FunctionFactTable {
    FunctionFactTable::from_raw(
        wire.entries
            .into_iter()
            .map(|(def_id, fact)| (def_id, map_function_fact(fact)))
            .collect(),
        wire.entry.map(map_function_fact),
    )
}

/// Restore returned-borrow origins, required region relations, and last-use sites as carried facts.
fn map_provenance_table(wire: radix_hir_fhir::FunctionProvenanceTableWire) -> FunctionProvenanceTable {
    use radix_hir_fhir::{FunctionProvenanceWire, LastUseWire, RegionRelationshipWire, ReturnedBorrowWire};
    use radix_types::{RegionRelationship, ReturnedBorrowProvenance};

    /// Restore one function's ordered provenance records without recomputing borrow analysis.
    fn map_row(row: FunctionProvenanceWire) -> crate::semantic::FunctionProvenanceSummary {
        crate::semantic::FunctionProvenanceSummary {
            function: row.function,
            returned_borrow: match row.returned_borrow {
                ReturnedBorrowWire::None => ReturnedBorrowProvenance::None,
                ReturnedBorrowWire::Parameter(def_id) => ReturnedBorrowProvenance::Parameter(def_id),
                ReturnedBorrowWire::Definition(def_id) => ReturnedBorrowProvenance::Definition(def_id),
            },
            required_regions: row
                .required_regions
                .into_iter()
                .map(|rel: RegionRelationshipWire| RegionRelationship { from: rel.from, to: rel.to })
                .collect(),
            last_uses: row
                .last_uses
                .into_iter()
                .map(|fact: LastUseWire| crate::semantic::LastUseFact { borrower: fact.borrower, site: fact.site })
                .collect(),
        }
    }

    FunctionProvenanceTable::from_rows(wire.functions.into_iter().map(map_row).collect())
}

/// Restore the validated CLI contract without reanalyzing source declarations.
///
/// CLI record spans are not carried by these wire rows, so commands, options, and operands receive
/// default spans. Binding IDs and symbols still refer to this artifact's reconstructed arenas.
fn map_cli_program(wire: CliProgramWire) -> crate::cli::CliProgram {
    use radix_hir_fhir::{
        CliCommandWire, CliDefaultWire, CliExitWire, CliModeWire, CliOperandWire, CliOptionWire, CliTypeWire,
    };

    /// Preserve non-CLI, single-command, and subcommand modes as separate dispatch postures.
    fn map_cli_mode(w: &CliModeWire) -> crate::cli::CliMode {
        match w {
            CliModeWire::NotCli => crate::cli::CliMode::NotCli,
            CliModeWire::SingleCommand => crate::cli::CliMode::SingleCommand,
            CliModeWire::Subcommand => crate::cli::CliMode::Subcommand,
        }
    }

    /// Retain the argument parser's stored category, including the explicit unknown category.
    fn map_cli_type(w: &CliTypeWire) -> crate::cli::CliType {
        match w {
            CliTypeWire::Textus => crate::cli::CliType::Text,
            CliTypeWire::Numerus => crate::cli::CliType::Int,
            CliTypeWire::Fractus => crate::cli::CliType::Float,
            CliTypeWire::Bivalens => crate::cli::CliType::Bool,
            CliTypeWire::Octeti => crate::cli::CliType::Bytes,
            CliTypeWire::Ignotum => crate::cli::CliType::Unknown,
            CliTypeWire::ListaTextus => crate::cli::CliType::TextList,
            CliTypeWire::ListaNumerus => crate::cli::CliType::IntList,
        }
    }

    /// Keep typed default values; do not parse their display spelling a second time.
    fn map_cli_default(w: CliDefaultWire) -> crate::cli::CliDefault {
        match w {
            CliDefaultWire::Text(s) => crate::cli::CliDefault::Text(s),
            CliDefaultWire::Integer(i) => crate::cli::CliDefault::Integer(i),
            CliDefaultWire::Float(f) => crate::cli::CliDefault::Float(f),
            CliDefaultWire::Bool(b) => crate::cli::CliDefault::Bool(b),
            CliDefaultWire::Nil => crate::cli::CliDefault::Nil,
            CliDefaultWire::Expr(s) => crate::cli::CliDefault::Expr(s),
        }
    }

    /// Preserve literal, binding, and field-based exit selections, including unsupported form.
    fn map_cli_exit(w: CliExitWire) -> crate::cli::CliExit {
        match w {
            CliExitWire::Fixed(i) => crate::cli::CliExit::Fixed(i),
            CliExitWire::Binding(s) => crate::cli::CliExit::Binding(s),
            CliExitWire::Field { object, field } => crate::cli::CliExit::Field { object, field },
            CliExitWire::Unsupported => crate::cli::CliExit::Unsupported,
        }
    }

    /// Rebuild one option without manufacturing source coordinates absent from the wire.
    /// Optional names, descriptions, and defaults retain their stored absence.
    fn map_cli_option(w: CliOptionWire) -> crate::cli::CliOption {
        crate::cli::CliOption {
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
    fn map_cli_operand(w: CliOperandWire) -> crate::cli::CliOperand {
        crate::cli::CliOperand {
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
    fn map_cli_command(w: CliCommandWire) -> crate::cli::CliCommand {
        crate::cli::CliCommand {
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

    crate::cli::CliProgram {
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

// ---------------------------------------------------------------------------
// load_fhir
// ---------------------------------------------------------------------------

/// Load a single-unit postcard artifact as an owned analyzed module, without frontend re-entry.
///
/// The format decoder rejects unsupported schema versions and wire-shape hashes before accepting
/// the payload, then validates references and trailing bytes. Ordered symbols, type/index IDs,
/// resolver definitions, HIR, presentation, and carried facts retain their original relationships;
/// type caches and resolved-use lookup maps are rebuilt. Resolver import state is restored into
/// an otherwise fresh resolver; builtin registrations and ordinary lexical symbol state are not
/// recreated. The returned resolver is suitable for the carried emission lookups, not new source
/// analysis or continued ID allocation.
///
/// Original diagnostics and source identity are not returned on `AnalyzedModule`. Some metadata is
/// initialized empty rather than recomputed; see the module header. Recovery nodes and missing
/// optional expression types can survive decoding, so success establishes format and reconstruction
/// acceptance, not semantic validity or permission to emit on a particular target. The caller must
/// obtain bytes from a producer whose analysis it trusts; the stored source identity is not checked
/// against source contents. No filesystem access, diagnostic reporting, or tool execution occurs.
/// Resource bounds for arbitrarily large or deeply nested artifacts are not verified: decoding
/// allocates owned data, and reconstruction recursively visits provider units and symbolic ranges.
///
/// # Errors
///
/// Returns `HirArtifactError` for truncated or malformed bytes, unsupported schema or wire shape,
/// trailing bytes, failed referential integrity, or an invalid type snapshot in the unit or a
/// nested provider. Header rejection precedes payload integrity checks; the function returns no
/// partially reconstructed module on any error.
pub fn load_fhir(bytes: &[u8]) -> Result<AnalyzedModule, HirArtifactError> {
    // Decode must precede reconstruction: the constructors below rely on validated arena indices.
    let artifact = radix_hir_fhir::decode(bytes)?;
    reconstruct_unit(artifact)
}

/// Load a single-unit S-expression artifact as an owned analyzed module, without frontend re-entry.
///
/// The text codec checks the unit schema version and wire-shape hash, decodes exactly one
/// `(artifact ...)` document, and runs the same referential-integrity walk as [`load_fhir`]
/// before this adapter rebuilds live arenas through [`reconstruct_unit`]. Both loaders share
/// that reconstruction path, so arena, side-table, presentation, and carried-fact behavior is
/// identical between the postcard and S-expression forms; only the wire format differs. The
/// same acceptance limits apply: success establishes format and reconstruction acceptance,
/// not semantic validity, target permission, or source authenticity.
///
/// # Errors
/// Returns `HirArtifactError` for malformed or trailing text, an unsupported schema version
/// or wire shape, failed referential integrity, or an invalid type snapshot in the unit or a
/// nested provider. No partially reconstructed module is returned on any error.
pub fn load_fhir_sexp(text: &str) -> Result<AnalyzedModule, HirArtifactError> {
    let artifact = radix_hir_fhir::decode_sexp(text)?;
    reconstruct_unit(artifact)
}

/// Reconstruct a unit already accepted by the FHIR codec's integrity checks.
///
/// Both standalone and package loaders use this adapter so their arenas and side tables are
/// rebuilt consistently. This function does not repeat schema, wire-shape, or reference validation;
/// callers must not pass an arbitrary deserialized artifact. It consumes the snapshot, including
/// nested provider snapshots, and returns no partial unit on failure. The caller must establish
/// string-table uniqueness as well as index bounds: interner reconstruction deduplicates strings,
/// so duplicates would compact symbols and invalidate the already-checked HIR references.
///
/// # Errors
///
/// Returns `HirArtifactError::MalformedSnapshot` if a unit or provider type snapshot cannot be
/// rebuilt. Other integrity failures must have been caught by the caller's decode step.
pub(crate) fn reconstruct_unit(artifact: radix_hir_fhir::HirArtifact) -> Result<AnalyzedModule, HirArtifactError> {
    // Rebuild caches before installing the binder's generic call vectors. Specialization needs
    // the original explicit/inferred/defaulted choices, not inference rerun against loaded HIR.
    let mut types = TypeTable::from_snapshot(artifact.types)
        .map_err(|msg| HirArtifactError::MalformedSnapshot { kind: "types", detail: msg })?;
    types.resolved_generic_calls = artifact.resolved_generic_calls;
    types.ordering_contract = artifact.contract_roles.ordering;
    types.ordering_contract_bindings = artifact
        .contract_roles
        .ordering_bindings
        .into_iter()
        .collect();
    types.closing_contract = artifact.contract_roles.closing;
    types.sinking_contract = artifact.contract_roles.sinking;
    types.sinking_contract_bindings = artifact
        .contract_roles
        .sinking_bindings
        .into_iter()
        .collect();

    // Preserve order: a symbol is an index into this exact string table, not a textual lookup key.
    let interner = Interner::from_string_table(artifact.interner);

    // The emission-facing import snapshot omits ordinary definitions, scopes, and builtin
    // registrations. Do not resume source resolution against the resulting reset counters.
    let resolver = Resolver::from_snapshot(artifact.resolver);

    // Persisted use rows are authoritative; rebuild indexes without walking or resolving HIR.
    let resolved_uses: Vec<ResolvedUse> = artifact
        .resolved_uses
        .into_iter()
        .map(map_resolved_use)
        .collect();
    let resolved_uses = ResolvedUseIndex::from_snapshot(resolved_uses);

    let function_facts = map_function_fact_table(artifact.function_facts);

    let cli_program = artifact.cli_program.map(map_cli_program);

    let gpu_builtins: Vec<(crate::hir::DefId, radix_types::MirKernelBuiltin)> = artifact
        .gpu_builtins
        .into_iter()
        .map(|(def_id, builtin)| (def_id, map_gpu_builtin(builtin)))
        .collect();

    let provenance = map_provenance_table(artifact.capability_provenance);

    let analysis_stamp = crate::semantic::AnalysisStamp::from_persisted(artifact.analysis_stamp);

    let radix_lanes =
        crate::semantic::RadixLaneMetadata::from_snapshot(artifact.radix_lanes.into_iter().map(|entry| {
            let lane = match entry.lane {
                RadixLaneWire::Air => crate::semantic::RadixLane::Air,
                RadixLaneWire::Mir => crate::semantic::RadixLane::Mir,
                RadixLaneWire::HirDirect => crate::semantic::RadixLane::HirDirect,
            };
            let backward = entry
                .backward
                .map(|backward| crate::semantic::RadixBackward {
                    companion_name: backward.companion_name,
                    companion_def_id: backward.companion_def_id,
                    selected_params: backward.selected_params,
                });
            (entry.def_id, lane, backward)
        }));

    // The kernel requirement wire carries no tier; the tier lives on the HIR
    // annotations, so read it back from them before the HIR moves. This restores authored
    // posture, not a fresh device-eligibility or numeric-requirement analysis.
    let kernel_tiers = crate::semantic::passes::kernel_requirements::declared_kernel_tiers(&artifact.hir, &interner);

    let provider_units = provider_units_live(artifact.provider_units)?;
    let tensor_edge_policies = map_tensor_edge_policy_table(artifact.tensor_edge_policies);

    let mut unit = AnalyzedModule::from_loaded_with_presentation(
        analysis_stamp,
        interner,
        types,
        resolver,
        artifact.hir,
        artifact.presentation,
        cli_program,
        artifact.libraries,
        AnnotationContractMetadata::default(),
        function_facts,
        resolved_uses,
        QualifiedIdentityTable::default(),
        provenance,
        radix_lanes,
        gpu_builtins,
        tensor_edge_policies,
        map_kernel_eligibility(artifact.kernel_eligibility),
        GraphicsSourceFacts::default(),
        Vec::new(), // diagnostics
    );
    // Provider imports must use the carried analyses, not fresh disk reads that could silently
    // bind a different provider version than the one checked for this unit.
    unit.provider_units = provider_units;
    unit.discard_binding_exprs = artifact.discard_binding_exprs;
    unit.deprecations = artifact.deprecations;
    unit.shape_obligations = map_shape_obligations(artifact.shape_obligations);
    unit.kernel_requirements = map_kernel_requirements(artifact.kernel_requirements);
    unit.kernel_requirements.apply_tiers(&kernel_tiers);
    #[cfg(feature = "mir-core")]
    {
        let mut graphics_diagnostics = Vec::new();
        unit.graphics_source =
            crate::driver::rebuild_graphics_source_facts(&unit, "loaded FHIR artifact", &mut graphics_diagnostics);
        unit.diagnostics.extend(graphics_diagnostics);
    }
    // Display words are part of the analyzed unit's locale, not the loader's current default.
    unit.display_tokens = crate::runtime_contract::display_tokens::DisplayTokens {
        true_: artifact.display_tokens.true_,
        false_: artifact.display_tokens.false_,
        none: artifact.display_tokens.none,
        tuple: artifact.display_tokens.tuple,
    };
    Ok(unit)
}

/// Restore serialized per-kernel target reports; region reports are not carried and remain empty.
/// Tiers start at `Default` here and are restored from HIR annotations by the reconstruction
/// caller.
fn map_kernel_requirements(
    wire: radix_hir_fhir::KernelRequirementsWire,
) -> crate::semantic::passes::kernel_requirements::KernelRequirementsReport {
    use crate::semantic::passes::kernel_requirements as live;

    live::KernelRequirementsReport {
        kernels: wire
            .kernels
            .into_iter()
            .map(|kernel| live::KernelRequirement {
                def_id: kernel.def_id,
                name: kernel.name,
                tier: radix_hir::KernelTier::Default,
                carried_intermediates: kernel.carried_intermediates,
                narrowing_guards: Vec::new(),
                target_reports: kernel
                    .target_reports
                    .into_iter()
                    .map(|report| live::KernelTargetRequirement {
                        target: match report.target {
                            radix_hir_fhir::KernelTargetWire::MirAmd => crate::codegen::Target::MirAmd,
                            radix_hir_fhir::KernelTargetWire::MirMetal => crate::codegen::Target::MirMetal,
                            radix_hir_fhir::KernelTargetWire::MirWgsl => crate::codegen::Target::MirWgsl,
                        },
                        admitted: report.admitted,
                        recursive: report.recursive,
                        callees: report.callees,
                        widths: report
                            .widths
                            .into_iter()
                            .map(|width| live::KernelWidthRequirement {
                                span: width.span,
                                primitive: match width.primitive {
                                    radix_hir_fhir::KernelPrimitiveWire::Numerus => crate::semantic::Primitive::Int,
                                    radix_hir_fhir::KernelPrimitiveWire::Fractus => crate::semantic::Primitive::Float,
                                },
                                width: width.width,
                                policy: match width.policy {
                                    radix_hir_fhir::KernelNumericPolicyWire::Exact => live::KernelNumericPolicy::Exact,
                                    radix_hir_fhir::KernelNumericPolicyWire::Wrapping => {
                                        live::KernelNumericPolicy::Wrapping
                                    }
                                    radix_hir_fhir::KernelNumericPolicyWire::Saturating => {
                                        live::KernelNumericPolicy::Saturating
                                    }
                                    radix_hir_fhir::KernelNumericPolicyWire::SaturatingRanged => {
                                        live::KernelNumericPolicy::SaturatingRanged
                                    }
                                    radix_hir_fhir::KernelNumericPolicyWire::PolicyFloat => {
                                        live::KernelNumericPolicy::PolicyFloat
                                    }
                                },
                            })
                            .collect(),
                        extent_conditions: report
                            .extent_conditions
                            .into_iter()
                            .map(|condition| live::KernelExtentCondition {
                                span: condition.span,
                                range: map_kernel_value_range(condition.range),
                                minimum: condition.minimum,
                                maximum: condition.maximum,
                            })
                            .collect(),
                        trapping_stores: report
                            .trapping_stores
                            .into_iter()
                            .map(|store| live::KernelTrappingStore { span: store.span, width: store.width })
                            .collect(),
                        failures: report
                            .failures
                            .into_iter()
                            .map(map_kernel_requirement_failure)
                            .collect(),
                    })
                    .collect(),
            })
            .collect(),
        regions: Vec::new(),
    }
}

/// Preserve symbolic bounds rather than evaluating them in a newly inferred environment.
fn map_kernel_value_range(
    wire: radix_hir_fhir::KernelValueRangeWire,
) -> crate::semantic::passes::kernel_requirements::KernelValueRange {
    crate::semantic::passes::kernel_requirements::KernelValueRange {
        minimum: map_kernel_range_expr(wire.minimum),
        maximum: map_kernel_range_expr(wire.maximum),
    }
}

/// Rebuild the owned symbolic range tree, retaining shape ordinals and definition references.
fn map_kernel_range_expr(
    wire: radix_hir_fhir::KernelRangeExprWire,
) -> crate::semantic::passes::kernel_requirements::KernelRangeExpr {
    use crate::semantic::passes::kernel_requirements::KernelRangeExpr as Live;
    match wire {
        radix_hir_fhir::KernelRangeExprWire::Constant(value) => Live::Constant(value),
        radix_hir_fhir::KernelRangeExprWire::Shape(index) => Live::Shape(index),
        radix_hir_fhir::KernelRangeExprWire::Add(lhs, rhs) => {
            Live::Add(Box::new(map_kernel_range_expr(*lhs)), Box::new(map_kernel_range_expr(*rhs)))
        }
        radix_hir_fhir::KernelRangeExprWire::Subtract(lhs, rhs) => {
            Live::Subtract(Box::new(map_kernel_range_expr(*lhs)), Box::new(map_kernel_range_expr(*rhs)))
        }
        radix_hir_fhir::KernelRangeExprWire::Multiply(lhs, rhs) => {
            Live::Multiply(Box::new(map_kernel_range_expr(*lhs)), Box::new(map_kernel_range_expr(*rhs)))
        }
        radix_hir_fhir::KernelRangeExprWire::FloorDivide(lhs, rhs) => {
            Live::FloorDivide(Box::new(map_kernel_range_expr(*lhs)), Box::new(map_kernel_range_expr(*rhs)))
        }
        radix_hir_fhir::KernelRangeExprWire::Minimum(lhs, rhs) => {
            Live::Minimum(Box::new(map_kernel_range_expr(*lhs)), Box::new(map_kernel_range_expr(*rhs)))
        }
        radix_hir_fhir::KernelRangeExprWire::Maximum(lhs, rhs) => {
            Live::Maximum(Box::new(map_kernel_range_expr(*lhs)), Box::new(map_kernel_range_expr(*rhs)))
        }
        radix_hir_fhir::KernelRangeExprWire::Parameter(def_id) => Live::Parameter(def_id),
    }
}

/// Preserve structured admission failures and source spans for later target reporting.
fn map_kernel_requirement_failure(
    wire: radix_hir_fhir::KernelRequirementFailureWire,
) -> crate::semantic::passes::kernel_requirements::KernelRequirementFailure {
    use crate::semantic::passes::kernel_requirements::KernelRequirementFailure as Live;
    match wire {
        radix_hir_fhir::KernelRequirementFailureWire::RecursiveCall => Live::RecursiveCall,
        radix_hir_fhir::KernelRequirementFailureWire::CalleeNotAdmitted { callee } => {
            Live::CalleeNotAdmitted { callee }
        }
        radix_hir_fhir::KernelRequirementFailureWire::UnsupportedIntegerWidth { span, width } => {
            Live::UnsupportedIntegerWidth { span, width }
        }
        radix_hir_fhir::KernelRequirementFailureWire::UnsupportedFloatWidth { span, width } => {
            Live::UnsupportedFloatWidth { span, width }
        }
        radix_hir_fhir::KernelRequirementFailureWire::IntermediateOutOfRange { span, range } => {
            Live::IntermediateOutOfRange { span, range: map_kernel_value_range(range) }
        }
        radix_hir_fhir::KernelRequirementFailureWire::StoreOutOfRange { span, range } => {
            Live::StoreOutOfRange { span, range: map_kernel_value_range(range) }
        }
        radix_hir_fhir::KernelRequirementFailureWire::UnsupportedIntegerRange { span } => {
            Live::UnsupportedIntegerRange { span }
        }
        radix_hir_fhir::KernelRequirementFailureWire::DivideByZeroPossible { span } => {
            Live::DivideByZeroPossible { span }
        }
        radix_hir_fhir::KernelRequirementFailureWire::NegativeShiftCountPossible { span } => {
            Live::NegativeShiftCountPossible { span }
        }
        radix_hir_fhir::KernelRequirementFailureWire::TensorEdgePolicyDeferred { span } => {
            Live::TensorEdgePolicyDeferred { span }
        }
        radix_hir_fhir::KernelRequirementFailureWire::CheckedStoreLoweringUnsupported { span, width } => {
            Live::CheckedStoreLoweringUnsupported { span, width }
        }
        radix_hir_fhir::KernelRequirementFailureWire::SaturatingLoweringDeferred { span, width } => {
            Live::SaturatingLoweringDeferred { span, width }
        }
    }
}

/// Rebuild call, function, store, and size-binding lookups together with proven index sites.
/// Shape relations remain runtime obligations, not proofs of equality; only `proven_indexes`
/// carries the producer's bounds proofs. No relation is discharged and no bounds proof is
/// recomputed during loading. The consumer must retain the matching HIR and index arena.
fn map_shape_obligations(wire: radix_hir_fhir::ShapeObligationTableWire) -> crate::semantic::ShapeObligationTable {
    let map_relations = |relations: Vec<radix_hir_fhir::ShapeRelationWire>| {
        relations
            .into_iter()
            .map(|relation| crate::semantic::ShapeRelation {
                left: relation.left,
                right: relation.right,
                span: relation.span,
                boundary: match relation.boundary {
                    radix_hir_fhir::ShapeRelationBoundaryWire::Call => crate::semantic::ShapeRelationBoundary::Call,
                    radix_hir_fhir::ShapeRelationBoundaryWire::FunctionEntry => {
                        crate::semantic::ShapeRelationBoundary::FunctionEntry
                    }
                    radix_hir_fhir::ShapeRelationBoundaryWire::FunctionReturn => {
                        crate::semantic::ShapeRelationBoundary::FunctionReturn
                    }
                    radix_hir_fhir::ShapeRelationBoundaryWire::Store => crate::semantic::ShapeRelationBoundary::Store,
                },
            })
            .collect()
    };
    let map_bindings = |bindings: Vec<radix_hir_fhir::RuntimeSizeBindingWire>| {
        bindings
            .into_iter()
            .map(|binding| crate::semantic::RuntimeSizeBinding {
                parameter: binding.parameter,
                witness: binding.witness,
                span: binding.span,
            })
            .collect()
    };
    crate::semantic::ShapeObligationTable {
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
    }
}

/// Rebuild nested provider analyses in fresh `Arc<Mutex<_>>` containers without source access.
///
/// Failed carriage entries keep their messages rather than becoming missing imports. Unit entries
/// restore their own arenas and nested view; diagnostics start empty because diagnostic vectors
/// are not carried by this format. Callers must have validated each provider's references already.
/// Invalid provider type snapshots return `HirArtifactError::MalformedSnapshot` before any consumer
/// unit is returned; earlier local allocations are dropped on failure. Each provider's numeric
/// IDs refer to its own reconstructed arenas, not the importing unit's. This restores a tree of
/// carried snapshots rather than interning shared provider analyses across equal import paths.
fn provider_units_live(
    wire: BTreeMap<String, radix_hir_fhir::ProviderCarriageEntryWire>,
) -> Result<crate::driver::ProviderUnitView, HirArtifactError> {
    use crate::driver::{CarriedProviderUnit, ProviderUnit};

    let mut units = BTreeMap::new();
    for (import_path, entry) in wire {
        let carried = match entry {
            radix_hir_fhir::ProviderCarriageEntryWire::Failed { message } => CarriedProviderUnit::Failed { message },
            radix_hir_fhir::ProviderCarriageEntryWire::Unit(fragment) => {
                let fragment = *fragment;
                let mut types = TypeTable::from_snapshot(fragment.types)
                    .map_err(|msg| HirArtifactError::MalformedSnapshot { kind: "types", detail: msg })?;
                types.resolved_generic_calls = fragment.resolved_generic_calls;
                let nested = provider_units_live(fragment.nested)?;
                CarriedProviderUnit::Unit(std::sync::Arc::new(std::sync::Mutex::new(ProviderUnit {
                    hir: fragment.hir,
                    types,
                    interner: Interner::from_string_table(fragment.interner),
                    resolver: Resolver::from_snapshot(fragment.resolver),
                    tensor_edge_policies: map_tensor_edge_policy_table(fragment.tensor_edge_policies),
                    shape_obligations: map_shape_obligations(fragment.shape_obligations),
                    diagnostics: Vec::new(),
                    nested,
                })))
            }
        };
        units.insert(import_path, carried);
    }
    Ok(crate::driver::ProviderUnitView { units })
}

/// Restore the original typed-body eligibility report without rerunning its checker.
///
/// Proven, conditional, rejected, and unproven states remain distinct, with their dependency IDs
/// and structured refusal facts unchanged. Missing rows remain absent; loading must not promote
/// an unrecorded or conditional function into a proven helper. Codec consistency checks do not
/// replace the producer's original analysis or establish launch permission.
fn map_kernel_eligibility(
    wire: radix_hir_fhir::KernelEligibilityWire,
) -> crate::semantic::passes::kernel_eligibility::KernelEligibilityReport {
    use crate::semantic::passes::kernel_eligibility::{
        EligibilityDiagnostic, EligibilityReason as R, EligibilityStatus as S, FunctionEligibility,
        KernelEligibilityReport,
    };
    use radix_hir_fhir::{EligibilityReasonWire as W, EligibilityStatusWire as T};
    KernelEligibilityReport {
        functions: wire
            .functions
            .into_iter()
            .map(|(id, row)| {
                let status = match row.status {
                    T::Proven => S::Proven,
                    T::Conditional => S::Conditional,
                    T::Rejected => S::Rejected,
                    T::Unproven => S::Unproven,
                };
                let reasons = row
                    .reasons
                    .into_iter()
                    .map(|reason| match reason {
                        W::Legality(error) => R::Legality(EligibilityDiagnostic {
                            code: error.code,
                            issue: error.issue,
                            span: error.span,
                            args: error.args,
                        }),
                        W::MissingBody => R::MissingBody,
                        W::MissingAnalysis => R::MissingAnalysis,
                        W::UnresolvedDependency(id) => R::UnresolvedDependency(id),
                        W::Generic => R::Generic,
                        W::OutsideSupportedSubset(span) => R::OutsideSupportedSubset(span),
                        W::UnknownCall(span) => R::UnknownCall(span),
                        W::Recursion => R::Recursion,
                        W::Dependency(id) => R::Dependency(id),
                    })
                    .collect();
                (id, FunctionEligibility { status, reasons, dependencies: row.dependencies })
            })
            .collect(),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[path = "artifact_test.rs"]
mod tests;

#[cfg(test)]
#[path = "load_fhir_sexp_test.rs"]
mod load_fhir_sexp_tests;

#[cfg(test)]
#[path = "discard_test.rs"]
mod discard_tests;
