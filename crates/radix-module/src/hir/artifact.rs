//! Rebuild one analyzed module and its companion arenas from FHIR bytes.
//!
//! The text loader delegates schema-version, wire-shape, and referential-integrity gates to
//! [`radix_hir_fhir::decode_sexp`], then reconstructs runtime lookup structures. The package loader uses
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
#[cfg(feature = "mir-core")]
use crate::driver::GraphicsSourceFacts;
use crate::semantic::{
    AnnotationContractMetadata, CaptureFact, CaptureMode, FunctionFact, FunctionFactTable, FunctionProvenanceTable,
    ResolvedUse, ResolvedUseIndex, ResolvedUseKey, ResolvedUseKind, Resolver,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir_fhir::{
    CaptureFactWire, CaptureModeWire, CliProgramWire, FunctionFactTableWire, FunctionFactWire, GpuBuiltinWire,
    HirArtifactError, RadixLaneWire, ResolvedUseKeyWire, ResolvedUseKindWire, ResolvedUseWire,
};
#[cfg(test)]
use radix_types::TypeTable;
use std::collections::BTreeMap;

#[path = "artifact_portable_validity.rs"]
mod portable_validity;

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

/// Rebuild discipline facts instead of inferring them on post-analysis HIR.
fn map_callable_discipline(
    rows: Vec<radix_hir_fhir::CallableDisciplineWire>,
) -> crate::semantic::passes::callable_discipline::CallableDisciplineReport {
    use crate::semantic::passes::callable_discipline::{CallableDiscipline, CallableKey, Discipline};
    use radix_hir_fhir::CallableDisciplineKeyWire as Key;

    rows.into_iter()
        .map(|row| {
            let key = match row.key {
                Key::Function(id) => CallableKey::Function(id),
                Key::Method(owner, name) => CallableKey::Method(owner, name),
                Key::InterfaceMethod(owner, name) => CallableKey::InterfaceMethod(owner, name),
                Key::Closure(id) => CallableKey::Closure(id),
            };
            let authored = Discipline { is_pure: row.authored_pure, is_static: row.authored_static };
            let settled = Discipline { is_pure: row.settled_pure, is_static: row.settled_static };
            (key, CallableDiscipline { authored, settled })
        })
        .collect()
}

/// Restore returned-borrow origins, required region relations, and last-use sites as carried facts.
fn map_provenance_table(wire: radix_hir_fhir::FunctionProvenanceTableWire) -> FunctionProvenanceTable {
    use radix_hir_fhir::{FunctionProvenanceWire, LastUseWire, RegionRelationshipWire, ReturnedBorrowWire};
    use radix_types::{RegionRelationship, ReturnedBorrowProvenance};

    /// Restore one function's ordered provenance records without recomputing borrow analysis.
    fn map_row(row: FunctionProvenanceWire) -> crate::semantic::FunctionProvenanceSummary {
        crate::semantic::FunctionProvenanceSummary {
            function: row.function,
            returned_borrow: match &row.returned_borrow {
                ReturnedBorrowWire::None => ReturnedBorrowProvenance::None,
                ReturnedBorrowWire::Parameter(def_id) => ReturnedBorrowProvenance::Parameter(*def_id),
                ReturnedBorrowWire::Parameters(def_ids) => ReturnedBorrowProvenance::Parameters(def_ids.clone()),
                ReturnedBorrowWire::Definition(def_id) => ReturnedBorrowProvenance::Definition(*def_id),
                ReturnedBorrowWire::Receiver(def_id) => ReturnedBorrowProvenance::Receiver(*def_id),
                ReturnedBorrowWire::ReceiverAndParameters { receiver, parameters } => {
                    ReturnedBorrowProvenance::ReceiverAndParameters {
                        receiver: *receiver,
                        parameters: parameters.clone(),
                    }
                }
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

/// Load a single-unit S-expression artifact as an owned analyzed module, without frontend re-entry.
///
/// The text codec checks the unit schema version and wire-shape hash, decodes exactly one
/// `(artifact ...)` document, and runs the referential-integrity walk before this adapter
/// rebuilds live arenas through [`reconstruct_unit`]. Success establishes format and
/// reconstruction acceptance, not semantic validity, target permission, or source
/// authenticity. This analyzed-unit adapter conservatively
/// rejects untyped executable expressions other than paths in the unit or its providers. Paths
/// can be untyped assignment places after successful analysis.
///
/// # Errors
/// Returns `HirArtifactError` for malformed or trailing text, an unsupported schema version
/// or wire shape, failed referential integrity, incomplete executable expressions, or an invalid
/// type snapshot in the unit or a nested provider. No partially reconstructed module is returned
/// on any error.
pub fn load_hir_sexp(text: &str) -> Result<AnalyzedModule, HirArtifactError> {
    let (artifact, neutral_facts) = radix_hir_fhir::decode_sexp_with_kernel_facts(text)?;
    portable_validity::check(&artifact)?;
    reconstruct_unit_with_kernel_facts(artifact, &neutral_facts)
}

/// Decode and reconstruct a package unit from its S-expression payload.
///
/// # Errors
/// Returns an error for invalid unit data or arena reconstruction.
pub fn load_package_unit_sexp(text: &str) -> Result<AnalyzedModule, HirArtifactError> {
    let (artifact, neutral_facts) = radix_hir_fhir::decode_sexp_with_kernel_facts(text)?;
    reconstruct_unit_with_kernel_facts(artifact, &neutral_facts)
}

/// Decode and reconstruct a package unit against verified package-scoped external definitions.
///
/// Standalone [`radix_hir_fhir::decode_sexp`], [`load_hir_sexp`], and [`load_package_unit_sexp`]
/// remain strict and reject unowned external `DefId`s. Only references explicitly verified by
/// `external_defs` are admitted during decoding.
///
/// # Errors
/// Returns `HirArtifactError` for malformed or trailing text, an unsupported schema version or
/// wire shape, failed package-scoped referential integrity, incomplete executable expressions, or
/// an invalid type snapshot in the unit or a nested provider. No partially reconstructed module
/// is returned on any error.
pub fn load_package_unit_sexp_with_external_defs(
    text: &str,
    external_defs: &radix_hir_fhir::ExternalDefinitionMap,
) -> Result<AnalyzedModule, HirArtifactError> {
    let (artifact, neutral_facts) =
        radix_hir_fhir::decode_sexp_with_external_defs_and_kernel_facts(text, external_defs)?;
    portable_validity::check(&artifact)?;
    reconstruct_unit_with_kernel_facts(artifact, &neutral_facts)
}

/// Restore a decoded canonical module including its separate neutral kernel facts.
///
/// # Errors
/// Fails on invalid snapshots or unsupported portable inputs.
#[doc(hidden)]
pub fn load_canonical_snapshot(doc: radix_hir_fhir::CanonicalHirDocument) -> Result<AnalyzedModule, HirArtifactError> {
    radix_hir_fhir::validate_hir_artifact(&doc.artifact)?;
    portable_validity::check(&doc.artifact)?;
    reconstruct_unit_with_kernel_facts(doc.artifact, &doc.kernel_facts)
}

/// Validate and reconstruct a standalone in-memory package artifact.
///
/// # Errors
/// Returns an error for an invalid artifact or an invalid reconstructed arena.
pub fn load_package_unit_artifact(artifact: radix_hir_fhir::HirArtifact) -> Result<AnalyzedModule, HirArtifactError> {
    radix_hir_fhir::validate_hir_artifact(&artifact)?;
    portable_validity::check(&artifact)?;
    reconstruct_unit(artifact)
}

/// Validate and reconstruct an in-memory package unit against verified external definitions.
///
/// Standalone [`radix_hir_fhir::validate_hir_artifact`] remains strict and unchanged.
///
/// # Errors
/// Returns `HirArtifactError` for failed package-scoped referential integrity, incomplete
/// executable expressions, or an invalid type snapshot in the unit or a nested provider. No
/// partially reconstructed module is returned on any error.
pub fn reconstruct_package_unit_with_external_defs(
    artifact: radix_hir_fhir::HirArtifact,
    external_defs: &radix_hir_fhir::ExternalDefinitionMap,
) -> Result<AnalyzedModule, HirArtifactError> {
    radix_hir_fhir::validate_hir_artifact_with_external_defs(&artifact, external_defs)?;
    portable_validity::check(&artifact)?;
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
#[doc(hidden)]
pub fn reconstruct_unit(artifact: radix_hir_fhir::HirArtifact) -> Result<AnalyzedModule, HirArtifactError> {
    reconstruct_unit_with_kernel_facts(artifact, &[])
}

pub(crate) fn reconstruct_unit_with_kernel_facts(
    artifact: radix_hir_fhir::HirArtifact,
    neutral_facts: &[radix_hir_fhir::KernelNeutralFactsWire],
) -> Result<AnalyzedModule, HirArtifactError> {
    let radix_hir_fhir::loaded::LoadedUnit {
        artifact,
        mut types,
        mut interner,
        tensor_edge_policies,
        provider_units,
        shape_obligations,
        failable_facts: _,
        cli_program: _,
        display_tokens: _,
    } = radix_hir_fhir::loaded::reconstruct(artifact)?;

    // The emission-facing import snapshot omits ordinary definitions, scopes, and builtin
    // registrations. Do not resume source resolution against the resulting reset counters.
    let mut resolver = super::resolver_snapshot::resolver_from_snapshot(artifact.resolver);
    resolver.restore_artifact_nominals(&artifact.hir, &types, &mut interner);
    resolver
        .restore_artifact_sizes(&artifact.hir, &artifact.presentation, &types)
        .map_err(|id| HirArtifactError::InvalidPresentation {
            issue: "invalid_associated_size_supply",
            anchor: id.0,
        })?;
    crate::semantic::artifact_expr_facts::restore_artifact_expr_facts(&artifact.hir, &mut types, &interner).map_err(
        |err| HirArtifactError::MalformedSnapshot {
            kind: "expr_facts",
            detail: format!("{} (anchor {})", err.issue, err.anchor),
        },
    )?;
    if let Some(def_id) = artifact.conversation_constructor {
        resolver.restore_artifact_conversation_constructor(def_id);
    }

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

    let radix_lanes = map_radix_lanes(artifact.radix_lanes);

    // The kernel requirement wire carries no tier; the tier lives on the HIR
    // annotations, so read it back from them before the HIR moves. This restores authored
    // posture, not a fresh device-eligibility or numeric-requirement analysis.
    let kernel_tiers = crate::semantic::passes::kernel_requirements::declared_kernel_tiers(&artifact.hir, &interner);

    let provider_units = provider_units_live(provider_units)?;
    reconstruct_unit_space_domains_with_providers(
        &artifact.hir,
        &mut types,
        &mut resolver,
        &mut interner,
        &provider_units,
        &BTreeMap::new(),
    );

    let qualified_identities = crate::semantic::build_qualified_identities(&artifact.libraries, &interner);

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
        qualified_identities,
        provenance,
        radix_lanes,
        gpu_builtins,
        tensor_edge_policies,
        map_kernel_eligibility(artifact.kernel_eligibility),
        #[cfg(feature = "mir-core")]
        GraphicsSourceFacts::default(),
        Vec::new(), // diagnostics
    );
    unit.dependency_facts_origin = crate::semantic::DependencyEvidenceOrigin::ReloadedSnapshot;
    // Provider imports must use the carried analyses, not fresh disk reads that could silently
    // bind a different provider version than the one checked for this unit.
    unit.provider_units = provider_units;
    unit.local_constant_facts = local_constant_facts_live(artifact.local_constant_facts);
    unit.callable_discipline = map_callable_discipline(artifact.callable_discipline);
    unit.discard_binding_exprs = artifact.discard_binding_exprs;
    unit.deprecations = artifact.deprecations;
    unit.shape_obligations = shape_obligations;
    unit.kernel_requirements = if neutral_facts.is_empty() {
        map_kernel_requirements(artifact.kernel_requirements)
    } else {
        derive_kernel_requirements_from_neutral(neutral_facts)
    };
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

fn map_kernel_width_requirement(
    width: radix_hir_fhir::KernelWidthRequirementWire,
) -> crate::semantic::passes::kernel_requirements::KernelWidthRequirement {
    use crate::semantic::passes::kernel_requirements as live;

    live::KernelWidthRequirement {
        span: width.span,
        primitive: match width.primitive {
            radix_hir_fhir::KernelPrimitiveWire::Numerus => crate::semantic::Primitive::Int,
            radix_hir_fhir::KernelPrimitiveWire::Fractus => crate::semantic::Primitive::Float,
        },
        width: width.width,
        policy: match width.policy {
            radix_hir_fhir::KernelNumericPolicyWire::Exact => live::KernelNumericPolicy::Exact,
            radix_hir_fhir::KernelNumericPolicyWire::Wrapping => live::KernelNumericPolicy::Wrapping,
            radix_hir_fhir::KernelNumericPolicyWire::Saturating => live::KernelNumericPolicy::Saturating,
            radix_hir_fhir::KernelNumericPolicyWire::SaturatingRanged => live::KernelNumericPolicy::SaturatingRanged,
            radix_hir_fhir::KernelNumericPolicyWire::PolicyFloat => live::KernelNumericPolicy::PolicyFloat,
        },
    }
}

fn map_kernel_extent_condition(
    condition: radix_hir_fhir::KernelExtentConditionWire,
) -> crate::semantic::passes::kernel_requirements::KernelExtentCondition {
    crate::semantic::passes::kernel_requirements::KernelExtentCondition {
        span: condition.span,
        range: map_kernel_value_range(condition.range),
        minimum: condition.minimum,
        maximum: condition.maximum,
    }
}

/// Derive per-target kernel admission reports post-decode from target-neutral
/// kernel facts carried by canonical `(facts ...)` wire nodes.
fn derive_kernel_requirements_from_neutral(
    neutral_wire: &[radix_hir_fhir::KernelNeutralFactsWire],
) -> crate::semantic::passes::kernel_requirements::KernelRequirementsReport {
    use crate::semantic::passes::kernel_requirements as live;

    let live_facts: Vec<(crate::hir::DefId, live::KernelNeutralFacts)> = neutral_wire
        .iter()
        .map(|entry| {
            let facts = live::KernelNeutralFacts {
                recursive: entry.recursive,
                callees: entry.callees.clone(),
                widths: entry
                    .widths
                    .iter()
                    .cloned()
                    .map(map_kernel_width_requirement)
                    .collect(),
                extent_conditions: entry
                    .extent_conditions
                    .iter()
                    .cloned()
                    .map(map_kernel_extent_condition)
                    .collect(),
                trapping_stores: entry
                    .trapping_stores
                    .iter()
                    .map(|store| live::KernelTrappingStore { span: store.span, width: store.width })
                    .collect(),
                failures: entry
                    .failures
                    .iter()
                    .cloned()
                    .map(map_kernel_requirement_failure)
                    .collect(),
                wide_intermediates: entry
                    .wide_intermediates
                    .iter()
                    .map(|wide| live::KernelWideIntermediate {
                        span: wide.span,
                        width: wide.width,
                        native: wide.native,
                    })
                    .collect(),
            };
            (entry.def_id, facts)
        })
        .collect();
    let refs: Vec<(crate::hir::DefId, &live::KernelNeutralFacts)> = live_facts
        .iter()
        .map(|(def_id, facts)| (*def_id, facts))
        .collect();
    let mut derived = live::derive_module_device_target_reports(&refs);
    live::KernelRequirementsReport {
        kernels: neutral_wire
            .iter()
            .map(|entry| live::KernelRequirement {
                def_id: entry.def_id,
                name: entry.name.clone(),
                tier: radix_hir::KernelTier::Default,
                carried_intermediates: entry.carried_intermediates.clone(),
                narrowing_guards: Vec::new(),
                target_reports: derived.remove(&entry.def_id).unwrap_or_default(),
            })
            .collect(),
        regions: Vec::new(),
    }
}

/// Restore serialized per-kernel target reports from legacy schema-169 rows;
/// region reports are not carried and remain empty. Tiers start at `Default`
/// here and are restored from HIR annotations by the reconstruction caller.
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
                        },
                        admitted: report.admitted,
                        recursive: report.recursive,
                        callees: report.callees,
                        widths: report
                            .widths
                            .into_iter()
                            .map(map_kernel_width_requirement)
                            .collect(),
                        extent_conditions: report
                            .extent_conditions
                            .into_iter()
                            .map(map_kernel_extent_condition)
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

/// Restore lane requests and backward identities from the wire.
fn map_radix_lanes(entries: Vec<radix_hir_fhir::RadixLaneEntryWire>) -> crate::semantic::RadixLaneMetadata {
    crate::semantic::RadixLaneMetadata::from_snapshot(entries.into_iter().map(|entry| {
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
                forward_saved: backward
                    .forward_saved
                    .map(|saved| crate::semantic::radix_lane::RadixForwardSaved {
                        companion_name: saved.companion_name,
                        companion_def_id: saved.companion_def_id,
                        saves_def_id: saved.saves_def_id,
                        saves_type: saved.saves_type,
                    }),
            });
        (entry.def_id, lane, backward)
    }))
}

fn local_constant_facts_live(
    facts: Vec<radix_hir_fhir::LocalConstantFactWire>,
) -> Vec<crate::semantic::passes::local_constants::LocalConstantFact> {
    facts
        .into_iter()
        .map(|fact| crate::semantic::passes::local_constants::LocalConstantFact {
            owner: fact.owner,
            local: fact.local,
            dependencies: fact.dependencies,
            deferred: fact.deferred,
        })
        .collect()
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
    wire: BTreeMap<String, radix_hir_fhir::loaded::LoadedProviderEntry>,
) -> Result<crate::driver::ProviderUnitView, HirArtifactError> {
    use crate::driver::{CarriedProviderUnit, ProviderUnit};
    use radix_hir_fhir::loaded::LoadedProviderEntry;

    let mut units = BTreeMap::new();
    for (import_path, entry) in wire {
        let carried = match entry {
            LoadedProviderEntry::Failed { message } => CarriedProviderUnit::Failed { message },
            LoadedProviderEntry::Unit(unit) => {
                let radix_hir_fhir::loaded::LoadedProvider {
                    artifact,
                    mut types,
                    mut interner,
                    tensor_edge_policies,
                    shape_obligations,
                    radix_lanes,
                    kernel_eligibility,
                    nested,
                    local_constant_facts,
                } = *unit;
                let mut resolver = super::resolver_snapshot::resolver_from_snapshot(artifact.resolver);
                resolver.restore_artifact_nominals(&artifact.hir, &types, &mut interner);
                if let Some(def_id) = artifact.conversation_constructor {
                    resolver.restore_artifact_conversation_constructor(def_id);
                }
                crate::semantic::artifact_expr_facts::restore_artifact_expr_facts(&artifact.hir, &mut types, &interner)
                    .map_err(|err| HirArtifactError::MalformedSnapshot {
                        kind: "expr_facts",
                        detail: format!("{} (anchor {})", err.issue, err.anchor),
                    })?;
                let nested = provider_units_live(nested)?;
                reconstruct_unit_space_domains_with_providers(
                    &artifact.hir,
                    &mut types,
                    &mut resolver,
                    &mut interner,
                    &nested,
                    &BTreeMap::new(),
                );
                CarriedProviderUnit::Unit(std::sync::Arc::new(std::sync::Mutex::new(ProviderUnit {
                    hir: artifact.hir,
                    types,
                    interner,
                    resolver,
                    tensor_edge_policies,
                    shape_obligations,
                    radix_lanes: map_radix_lanes(radix_lanes),
                    kernel_eligibility: map_kernel_eligibility(kernel_eligibility),
                    diagnostics: Vec::new(),
                    nested,
                    // The wire carries no presentation, so the admission facts
                    // recorded by the provider's own analysis travel with it.
                    local_constant_facts: local_constant_facts_live(local_constant_facts),
                })))
            }
        };
        units.insert(import_path, carried);
    }
    Ok(crate::driver::ProviderUnitView { units })
}

/// Reconstruct [`radix_types::SpaceDomainSpec`] entries for imported and local `spatium`
/// declarations on a reloaded unit given its resolved `provider_units` and optional external
/// `FileInterface` contracts.
pub fn reconstruct_unit_space_domains_with_providers(
    hir: &crate::hir::HirModule,
    types: &mut crate::semantic::TypeTable,
    resolver: &mut Resolver,
    interner: &mut crate::lexer::Interner,
    provider_units: &crate::driver::ProviderUnitView,
    extra_file_interfaces: &BTreeMap<String, crate::file_interface::FileInterface>,
) {
    use crate::driver::{CarriedProviderUnit, ProviderUnit};
    use crate::file_interface::{
        FileExportKind, InterfaceLibraryIdentity, InterfaceSpaceDomain, snapshot_space_domain_with_identity,
    };
    use crate::hir::HirItemKind;

    fn collect_providers_flat(
        view: &crate::driver::ProviderUnitView,
        out: &mut Vec<std::sync::Arc<std::sync::Mutex<ProviderUnit>>>,
    ) {
        for carried in view.units.values() {
            if let CarriedProviderUnit::Unit(arc) = carried {
                out.push(std::sync::Arc::clone(arc));
                if let Ok(guard) = arc.lock() {
                    collect_providers_flat(&guard.nested, out);
                }
            }
        }
    }

    fn snapshot_from_provider(
        provider: &ProviderUnit,
        canonical_name: &str,
        module_identity: Option<&InterfaceLibraryIdentity>,
    ) -> Option<InterfaceSpaceDomain> {
        for item in &provider.hir.items {
            if let HirItemKind::Space(space) = &item.kind
                && provider.interner.resolve(space.name) == canonical_name
            {
                let spec = provider.types.space_domain(item.def_id)?;
                return snapshot_space_domain_with_identity(
                    spec,
                    &provider.types,
                    &provider.interner,
                    &provider.resolver,
                    module_identity,
                )
                .ok();
            }
        }
        for surface in provider.resolver.imported_space_surfaces() {
            if provider.interner.resolve(surface.canonical_name) == canonical_name
                && let Some(spec) = provider.types.space_domain(surface.space_def_id)
            {
                return snapshot_space_domain_with_identity(
                    spec,
                    &provider.types,
                    &provider.interner,
                    &provider.resolver,
                    module_identity,
                )
                .ok();
            }
        }
        None
    }

    fn mapping_from_provider(
        provider: &ProviderUnit,
        canonical_name: &str,
        module_identity: Option<&InterfaceLibraryIdentity>,
    ) -> Option<crate::file_interface::InterfaceSpaceMapping> {
        let id = provider
            .hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Space(space) if provider.interner.resolve(space.name) == canonical_name => {
                    Some(item.def_id)
                }
                _ => None,
            })
            .or_else(|| {
                provider
                    .resolver
                    .imported_space_surfaces()
                    .iter()
                    .find(|surface| provider.interner.resolve(surface.canonical_name) == canonical_name)
                    .map(|surface| surface.space_def_id)
            })?;
        let mapping = provider.types.space_mapping(id)?;
        let snapshot = |reference| {
            crate::file_interface::snapshot_space_ref(
                reference,
                &provider.types,
                &provider.interner,
                Some(&provider.resolver),
                module_identity,
            )
        };
        Some(crate::file_interface::InterfaceSpaceMapping {
            type_param_names: mapping
                .type_param_names
                .iter()
                .map(|name| provider.interner.resolve(*name).to_owned())
                .collect(),
            domain: snapshot(&mapping.domain).ok()?,
            codomain: snapshot(&mapping.codomain).ok()?,
            alias: mapping.alias.as_ref().map(snapshot).transpose().ok()?,
        })
    }

    fn family_from_provider(
        provider: &ProviderUnit,
        canonical_name: &str,
        identity: Option<&InterfaceLibraryIdentity>,
    ) -> Option<(
        Vec<Option<radix_syntax::SpaceParamKind>>,
        crate::file_interface::InterfaceSpaceFamily,
    )> {
        let id = provider.hir.items.iter().find_map(|item| match &item.kind {
            HirItemKind::Space(space) if provider.interner.resolve(space.name) == canonical_name => {
                Some((item.def_id, space.witness_kinds.clone()))
            }
            _ => None,
        });
        let (def_id, witness_kinds) = if let Some(pair) = id {
            pair
        } else {
            let def_id = provider
                .resolver
                .imported_space_surfaces()
                .iter()
                .find(|surface| provider.interner.resolve(surface.canonical_name) == canonical_name)
                .map(|surface| surface.space_def_id)?;
            (def_id, Vec::new())
        };
        let spec = provider.types.space_family(def_id)?;
        let family = crate::file_interface::snapshot_space_family_with_identity(
            spec,
            &provider.types,
            &provider.interner,
            &provider.resolver,
            identity,
        )
        .ok()?;
        Some((witness_kinds, family))
    }

    fn binder_from_provider(
        provider: &ProviderUnit,
        canonical_name: &str,
        identity: Option<&InterfaceLibraryIdentity>,
    ) -> Option<crate::file_interface::InterfaceSpaceBinder> {
        let id = provider
            .hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Space(space) if provider.interner.resolve(space.name) == canonical_name => {
                    Some(item.def_id)
                }
                _ => None,
            })
            .or_else(|| {
                provider
                    .resolver
                    .imported_space_surfaces()
                    .iter()
                    .find(|surface| provider.interner.resolve(surface.canonical_name) == canonical_name)
                    .map(|surface| surface.space_def_id)
            })?;
        let spec = provider.types.space_binder(id)?;
        crate::file_interface::snapshot_space_binder_with_identity(
            spec,
            &provider.types,
            &provider.interner,
            &provider.resolver,
            identity,
        )
        .ok()
    }

    fn relation_from_provider(
        provider: &ProviderUnit,
        canonical_name: &str,
        identity: Option<&InterfaceLibraryIdentity>,
    ) -> Option<crate::file_interface::InterfaceSpaceRef> {
        let id = provider
            .hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Space(space) if provider.interner.resolve(space.name) == canonical_name => {
                    Some(item.def_id)
                }
                _ => None,
            })
            .or_else(|| {
                provider
                    .resolver
                    .imported_space_surfaces()
                    .iter()
                    .find(|surface| provider.interner.resolve(surface.canonical_name) == canonical_name)
                    .map(|surface| surface.space_def_id)
            })?;
        crate::file_interface::snapshot_space_ref(
            provider.types.space_relation(id)?,
            &provider.types,
            &provider.interner,
            Some(&provider.resolver),
            identity,
        )
        .ok()
    }

    fn provider_matches_exports(provider: &ProviderUnit, surface_names: &[String]) -> bool {
        if surface_names.is_empty() {
            return true;
        }
        let mut decl_names: FxHashSet<&str> = FxHashSet::default();
        for item in &provider.hir.items {
            let name = match &item.kind {
                HirItemKind::Function(f) => Some(provider.interner.resolve(f.name)),
                HirItemKind::Struct(s) => Some(provider.interner.resolve(s.name)),
                HirItemKind::Enum(e) => Some(provider.interner.resolve(e.name)),
                HirItemKind::Interface(i) => Some(provider.interner.resolve(i.name)),
                HirItemKind::TypeAlias(a) => Some(provider.interner.resolve(a.name)),
                HirItemKind::Constant(c) => Some(provider.interner.resolve(c.name)),
                HirItemKind::Space(sp) => Some(provider.interner.resolve(sp.name)),
                HirItemKind::Schema(_) | HirItemKind::Import(_) => None,
            };
            if let Some(n) = name {
                decl_names.insert(n);
            }
        }
        for nested in provider.resolver.imported_space_surfaces() {
            decl_names.insert(provider.interner.resolve(nested.canonical_name));
        }
        surface_names
            .iter()
            .any(|s| decl_names.contains(s.as_str()))
    }

    fn domain_from_file_interface(
        iface: &crate::file_interface::FileInterface,
        canonical_name: &str,
    ) -> Option<InterfaceSpaceDomain> {
        if let Some(export) = iface.exports.get(canonical_name)
            && let FileExportKind::Space(space) = &export.kind
            && let Some(domain) = &space.domain
        {
            return Some(domain.clone());
        }
        iface
            .exports
            .values()
            .find_map(|export| match &export.kind {
                FileExportKind::Space(space) if space.name == canonical_name => space.domain.clone(),
                _ => None,
            })
    }

    let mut spec_by_ns: FxHashMap<String, String> = FxHashMap::default();
    for item in &hir.items {
        if let HirItemKind::Import(imp) = &item.kind {
            let spec = interner.resolve(imp.path).to_owned();
            if imp.selective {
                spec_by_ns.entry(spec.clone()).or_insert(spec);
            } else {
                for imp_item in &imp.items {
                    let ns = imp_item.alias.unwrap_or(imp_item.name);
                    spec_by_ns.insert(interner.resolve(ns).to_owned(), spec.clone());
                }
            }
        }
    }

    let mut flat_providers = Vec::new();
    collect_providers_flat(provider_units, &mut flat_providers);

    let mut pending = Vec::new();
    for surface in resolver.imported_space_surfaces() {
        if types.space_domain(surface.space_def_id).is_some()
            || types.space_mapping(surface.space_def_id).is_some()
            || types.space_relation(surface.space_def_id).is_some()
            || types.space_family(surface.space_def_id).is_some()
            || types.space_binder(surface.space_def_id).is_some()
        {
            continue;
        }
        let ns_name = interner.resolve(surface.namespace).to_owned();
        let canonical_name = interner.resolve(surface.canonical_name).to_owned();
        let export_surface_names: Vec<String> = surface
            .export_surfaces
            .iter()
            .map(|sym| interner.resolve(*sym).to_owned())
            .collect();

        let mut mapping = None;
        let mut domain = None;
        let mut relation = None;
        let mut family = None;
        let mut binder = None;
        if let Some(iface) = spec_by_ns
            .get(&ns_name)
            .and_then(|spec| extra_file_interfaces.get(spec))
            .or_else(|| extra_file_interfaces.get(&ns_name))
            .or_else(|| {
                surface.identity.as_ref().and_then(|id| {
                    extra_file_interfaces
                        .values()
                        .find(|iface| iface.identity.as_ref() == Some(id))
                })
            })
        {
            domain = domain_from_file_interface(iface, &canonical_name);
            relation = iface
                .exports
                .get(&canonical_name)
                .and_then(|export| match &export.kind {
                    FileExportKind::Space(space) => space.relation.clone(),
                    _ => None,
                })
                .or_else(|| {
                    iface
                        .exports
                        .values()
                        .find_map(|export| match &export.kind {
                            FileExportKind::Space(space) if space.name == canonical_name => space.relation.clone(),
                            _ => None,
                        })
                });
            mapping = iface
                .exports
                .get(&canonical_name)
                .and_then(|export| match &export.kind {
                    FileExportKind::Space(space) => space.mapping.clone(),
                    _ => None,
                })
                .or_else(|| {
                    iface
                        .exports
                        .values()
                        .find_map(|export| match &export.kind {
                            FileExportKind::Space(space) if space.name == canonical_name => space.mapping.clone(),
                            _ => None,
                        })
                });
            family = iface
                .exports
                .get(&canonical_name)
                .and_then(|export| match &export.kind {
                    FileExportKind::Space(space) => space
                        .family
                        .clone()
                        .map(|fam| (space.witness_kinds.clone(), fam)),
                    _ => None,
                })
                .or_else(|| {
                    iface
                        .exports
                        .values()
                        .find_map(|export| match &export.kind {
                            FileExportKind::Space(space) if space.name == canonical_name => space
                                .family
                                .clone()
                                .map(|fam| (space.witness_kinds.clone(), fam)),
                            _ => None,
                        })
                });
            binder = iface
                .exports
                .get(&canonical_name)
                .and_then(|export| match &export.kind {
                    FileExportKind::Space(space) => space.binder.clone(),
                    _ => None,
                })
                .or_else(|| {
                    iface
                        .exports
                        .values()
                        .find_map(|export| match &export.kind {
                            FileExportKind::Space(space) if space.name == canonical_name => space.binder.clone(),
                            _ => None,
                        })
                });
        }

        if domain.is_none()
            && mapping.is_none()
            && relation.is_none()
            && family.is_none()
            && binder.is_none()
            && let Some(CarriedProviderUnit::Unit(arc)) = spec_by_ns
                .get(&ns_name)
                .and_then(|spec| provider_units.units.get(spec))
                .or_else(|| provider_units.units.get(&ns_name))
        {
            if let Ok(guard) = arc.lock() {
                domain = snapshot_from_provider(&guard, &canonical_name, surface.identity.as_ref());
                mapping = mapping_from_provider(&guard, &canonical_name, surface.identity.as_ref());
                relation = relation_from_provider(&guard, &canonical_name, surface.identity.as_ref());
                family = family_from_provider(&guard, &canonical_name, surface.identity.as_ref());
                binder = binder_from_provider(&guard, &canonical_name, surface.identity.as_ref());
            }
        }

        if domain.is_none() && mapping.is_none() && relation.is_none() && family.is_none() && binder.is_none() {
            for arc in &flat_providers {
                let Ok(guard) = arc.lock() else {
                    continue;
                };
                if provider_matches_exports(&guard, &export_surface_names) {
                    domain = snapshot_from_provider(&guard, &canonical_name, surface.identity.as_ref());
                    mapping = mapping_from_provider(&guard, &canonical_name, surface.identity.as_ref());
                    relation = relation_from_provider(&guard, &canonical_name, surface.identity.as_ref());
                    family = family_from_provider(&guard, &canonical_name, surface.identity.as_ref());
                    binder = binder_from_provider(&guard, &canonical_name, surface.identity.as_ref());
                    if domain.is_some()
                        || mapping.is_some()
                        || relation.is_some()
                        || family.is_some()
                        || binder.is_some()
                    {
                        break;
                    }
                }
            }
        }

        pending.push((surface, mapping, domain, relation, family, binder));
    }

    let mut installed_relations = Vec::new();
    for (surface, mapping, domain, relation, _, _) in &pending {
        if mapping.is_some() || domain.is_some() {
            continue;
        }
        if let Some(relation) = relation
            && let Ok(reference) = crate::file_interface::import_space_ref_with_identity(
                relation,
                types,
                interner,
                Some(resolver),
                surface.identity.as_ref(),
            )
            && matches!(
                reference,
                radix_types::SpaceRef::Relation { .. } | radix_types::SpaceRef::Named(_)
            )
        {
            types.register_space_relation(surface.space_def_id, reference);
            installed_relations.push(surface.space_def_id);
        }
    }

    // Install mappings before domains so hash-map order never hides a mapping-valued axis target.
    let mut installed_mappings = Vec::new();
    for (surface, mapping, _, relation, _, _) in &pending {
        if relation.is_some() {
            continue;
        }
        let Some(mapping) = mapping else {
            continue;
        };
        let imported = (|| {
            let domain = crate::file_interface::import_space_ref_with_identity(
                &mapping.domain,
                types,
                interner,
                Some(resolver),
                surface.identity.as_ref(),
            )?;
            let codomain = crate::file_interface::import_space_ref_with_identity(
                &mapping.codomain,
                types,
                interner,
                Some(resolver),
                surface.identity.as_ref(),
            )?;
            let alias = mapping
                .alias
                .as_ref()
                .map(|reference| {
                    crate::file_interface::import_space_ref_with_identity(
                        reference,
                        types,
                        interner,
                        Some(resolver),
                        surface.identity.as_ref(),
                    )
                })
                .transpose()?;
            Ok::<_, crate::file_interface::FileInterfaceError>(radix_types::space::SpaceMappingSpec {
                type_param_names: mapping
                    .type_param_names
                    .iter()
                    .map(|name| interner.intern(name))
                    .collect(),
                domain,
                codomain,
                alias,
            })
        })();
        if let Ok(mapping) = imported {
            types.register_space_mapping(surface.space_def_id, mapping);
            installed_mappings.push(surface.space_def_id);
        }
    }

    let mut installed_domains = Vec::new();
    for (surface, _, domain, relation, _, _) in &pending {
        if relation.is_some() {
            continue;
        }
        let Some(domain) = domain else {
            continue;
        };
        resolver.install_space_domain_snapshot_with_identity(
            surface.space_def_id,
            domain,
            types,
            interner,
            surface.identity.as_ref(),
        );
        if types.space_domain(surface.space_def_id).is_some() {
            installed_domains.push(surface.space_def_id);
        }
    }

    // Install space families before binders so binder fibers can reference imported families.
    for (surface, _, _, _, family, _) in &pending {
        let Some((witness_kinds, family)) = family else {
            continue;
        };
        drop(resolver.install_space_family_snapshot_with_identity(
            surface.space_def_id,
            witness_kinds,
            family,
            types,
            interner,
            surface.identity.as_ref(),
        ));
    }

    for (surface, _, _, _, _, binder) in &pending {
        let Some(binder) = binder else {
            continue;
        };
        drop(resolver.install_space_binder_snapshot_with_identity(
            surface.space_def_id,
            binder,
            types,
            interner,
            surface.identity.as_ref(),
        ));
    }

    // Revalidate reconstructed mappings and domains to fixed point so corrupt, cyclic, or
    // dangling operand references from stale provider metadata cannot persist after reload.
    let mut removed_mapping = true;
    while removed_mapping {
        removed_mapping = false;
        for &space_def_id in &installed_relations {
            if types.space_relation(space_def_id).is_some()
                && !crate::file_interface::validate_space_mapping_ref(space_def_id, types, false)
            {
                types.remove_space_relation(space_def_id);
                removed_mapping = true;
            }
        }
        for &space_def_id in &installed_mappings {
            if types.space_mapping(space_def_id).is_none() {
                continue;
            }
            if !crate::file_interface::validate_space_mapping_ref(space_def_id, types, false) {
                types.remove_space_mapping(space_def_id);
                removed_mapping = true;
            }
        }
    }

    let mut removed_domain = true;
    while removed_domain {
        removed_domain = false;
        for &space_def_id in &installed_domains {
            let Some(domain_snapshot) = types.space_domain(space_def_id).cloned() else {
                continue;
            };
            if !crate::file_interface::validate_space_domain_references(&domain_snapshot, types, false)
                || !crate::file_interface::validate_space_predicate_for_domain(
                    &domain_snapshot.predicate,
                    &domain_snapshot,
                    types,
                )
            {
                types.remove_space_domain(space_def_id);
                removed_domain = true;
            }
        }
    }

    crate::semantic::reconstruct_space_domains_from_hir(hir, types, resolver);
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
#[path = "load_hir_sexp_test.rs"]
mod load_hir_sexp_tests;

#[cfg(test)]
#[path = "discard_test.rs"]
mod discard_tests;

#[cfg(test)]
#[path = "receiver_provenance_test.rs"]
mod receiver_provenance_tests;

#[cfg(test)]
#[path = "artifact_expr_facts_test.rs"]
mod artifact_expr_facts_tests;
