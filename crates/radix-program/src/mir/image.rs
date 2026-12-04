//! Bridge validated package MIR to an owned in-memory carrier and runner context.
//!
//! The carrier preserves type and symbol identities, validation metadata and optional device
//! payloads from the same lowering. Execution reconstructs and validates the context before
//! invoking the supplied host; it neither serializes nor reloads a package image. Device source
//! hashes read current files, and product callbacks and the host can have their own effects.

#[cfg_attr(not(feature = "interpreter"), allow(unused_imports))]
use super::{
    DefId, Diagnostic, FmirPackageImage, FmirPackageImageFormat, HashMap, HashSet, Host,
    LoweredMirUnit, MirClosureEnvironment, MirSeams, MirType, PackageRunStats, PathBuf,
    PreparedPackageMir, Symbol, TypeTable, TypeTableSnapshot, check_fmir_runtime_requirements,
    fnv64_hex, fs, mir_diag, mir_issue_diag,
};
#[cfg(feature = "interpreter")]
use super::{
    RunnerKernelPolicy, run_entry_with_process_exit, run_entry_with_stats_and_kernel_policy,
    runner_diagnostics,
};

/// Owned side tables needed to revalidate and interpret a source-built package image.
///
/// Definition, function, environment, type, and symbol IDs use the merged program's identity
/// spaces; this carrier performs no remapping or consistency checks. Keep it with the matching
/// program, type snapshot, and ordered interner strings. Fields absent from this carrier remain
/// at a fresh `MirValidationContext`'s defaults when it is applied; it is not a complete context
/// snapshot or a validation proof. In particular, device-function provenance travels separately
/// in `FmirPackageImage::device_function_metadata`, not in this carrier.
///
/// Source-built carriers copy these facts from validated lowering.
#[derive(Debug, Clone, Default)]
pub struct FmirValidationMetadata {
    /// Struct definition to instance-field types, keyed by merged-interner field symbols.
    /// A missing row supplies no field metadata; an empty row describes no recorded fields.
    pub struct_fields: HashMap<DefId, HashMap<Symbol, MirType>>,
    /// Struct definition to field symbols in declaration/display order; map iteration has no order.
    /// Keep each list consistent with the matching `struct_fields` schema.
    pub struct_field_order: HashMap<DefId, Vec<Symbol>>,
    /// Variant definition to payload symbols in declaration order, with common fields first.
    /// Each schema field must occur exactly once for positional validation and display.
    pub variant_field_order: HashMap<DefId, Vec<Symbol>>,
    /// Resolved display names for structs and enum variants; no interner lookup is needed.
    pub display_names: HashMap<DefId, String>,
    /// Deduplicated locale display tokens and merged function attribution; missing attribution
    /// leaves the runner's default display vocabulary in effect.
    pub display_tokens: radix_mir::MirDisplayTokens,
    /// Struct definition to generic parameter symbols in binding order for field substitution.
    /// An absent or empty list supplies no generic parameters.
    pub struct_type_params: HashMap<DefId, Vec<Symbol>>,
    /// Struct definition to declared implemented-contract definitions used by assignability checks.
    /// A missing or empty set carries no contract memberships.
    pub struct_contracts: HashMap<DefId, HashSet<DefId>>,
    /// Enum definition to generic parameter symbols in binding order for payload substitution.
    /// An absent or empty list supplies no generic parameters.
    pub enum_type_params: HashMap<DefId, Vec<Symbol>>,
    /// Fields lowering allows to be omitted (optional or default-initialized declarations);
    /// aggregate validation also accepts an explicit nil for fields in this set. An absent or
    /// empty set grants no omission rights.
    pub optional_struct_fields: HashMap<DefId, HashSet<Symbol>>,
    /// Fields declared `sponte`, recorded as nullable independently of default-based omission.
    /// An absent or empty set records no nullable fields.
    pub nullable_struct_fields: HashMap<DefId, HashSet<Symbol>>,
    /// Fields declared `mut`/`varia`, distinguishing writable tensor fields under a `mut`
    /// class kernel parameter from `let`/`fixum` fields.
    pub mutable_struct_fields: HashMap<DefId, HashSet<Symbol>>,
    /// Nominal struct definitions flagged as opaque runtime carriers by lowering.
    /// An empty set classifies no struct payload as runtime-managed storage.
    pub opaque_structs: HashSet<DefId>,
    /// Canonical conversation-handle definition for sermo resource, view, and close operations.
    /// `None` means the validator cannot prove a receiver belongs to this family; it is not a
    /// wildcard. Storage release and cursor draining do not require this nominal identity.
    pub sermo_def: Option<DefId>,
    /// Canonical outbound-view definition for sermo send, flush, and finish receiver checks.
    /// `None` supplies no outbound-family proof; finish can also accept the inbound family.
    pub meus_def: Option<DefId>,
    /// Canonical inbound-view definition for sermo receive, cursor, and finish receiver checks.
    /// `None` supplies no inbound-family proof; finish can also accept the outbound family.
    pub tuus_def: Option<DefId>,
    /// Per-struct field-name overrides for JSON/wire conversion. Absence selects the interned field
    /// spelling; an explicitly empty string is still an override.
    pub json_struct_field_keys: HashMap<DefId, HashMap<Symbol, String>>,
    /// Variant definition to its parent enum definition; required for enum aggregate validation.
    /// Must agree with `enum_variants`; absence supplies no parent relationship.
    pub variant_parents: HashMap<DefId, DefId>,
    /// Enum definition to variants in declaration/tag order; an empty list carries no variants.
    pub enum_variants: HashMap<DefId, Vec<DefId>>,
    /// Variant definition to its zero-based position in `enum_variants`; validation-token
    /// construction rebuilds this index from the enum lists before checking the program.
    pub variant_positions: HashMap<DefId, usize>,
    /// Variant definition to payload-field types, including common fields, keyed by symbols in the
    /// merged interner. An empty row describes a unit payload; an absent row supplies no schema.
    pub variant_fields: HashMap<DefId, HashMap<Symbol, MirType>>,
    /// Closure environment layouts and capture metadata in merged identity spaces. Snapshots sort
    /// by environment ID; application keys by ID, with a later duplicate replacing an earlier one.
    pub closure_environments: Vec<MirClosureEnvironment>,
    /// Exact `@ ad` route string to handler source definition for in-process runner dispatch.
    /// An empty map registers no handlers.
    pub ad_routes: HashMap<String, DefId>,
}

/// Clone the selected validation side tables without changing any merged identities.
/// This is not a full context snapshot: signatures, layouts, external identities, method
/// definitions, package identity, and scalar-domain facts are omitted. Closure environments are
/// sorted by ID to remove hash-map iteration order from that vector; callers must also carry the
/// matching type/interner snapshot and program. No serialization or validation occurs here.
pub(super) fn snapshot_validation_metadata(
    validation: &radix_mir::MirValidationContext<'_>,
) -> FmirValidationMetadata {
    let mut closure_environments = validation
        .closure_environments
        .values()
        .cloned()
        .collect::<Vec<_>>();
    closure_environments.sort_by_key(|environment| environment.id.0);
    FmirValidationMetadata {
        struct_fields: validation
            .struct_fields
            .iter()
            .map(|(def, fields)| (*def, fields.iter().map(|(name, ty)| (*name, *ty)).collect()))
            .collect(),
        struct_field_order: validation
            .struct_field_order
            .iter()
            .map(|(def, order)| (*def, order.clone()))
            .collect(),
        variant_field_order: validation
            .variant_field_order
            .iter()
            .map(|(def, order)| (*def, order.clone()))
            .collect(),
        display_names: validation.display_names.clone().into_iter().collect(),
        display_tokens: validation.display_tokens.clone(),
        struct_type_params: validation
            .struct_type_params
            .iter()
            .map(|(def, params)| (*def, params.clone()))
            .collect(),
        struct_contracts: validation
            .struct_contracts
            .iter()
            .map(|(def, contracts)| (*def, contracts.iter().copied().collect()))
            .collect(),
        enum_type_params: validation
            .enum_type_params
            .iter()
            .map(|(def, params)| (*def, params.clone()))
            .collect(),
        optional_struct_fields: validation
            .optional_struct_fields
            .iter()
            .map(|(def, fields)| (*def, fields.iter().copied().collect()))
            .collect(),
        nullable_struct_fields: validation
            .nullable_struct_fields
            .iter()
            .map(|(def, fields)| (*def, fields.iter().copied().collect()))
            .collect(),
        mutable_struct_fields: validation
            .mutable_struct_fields
            .iter()
            .map(|(def, fields)| (*def, fields.iter().copied().collect()))
            .collect(),
        opaque_structs: validation.opaque_structs.iter().copied().collect(),
        sermo_def: validation.sermo_def,
        meus_def: validation.meus_def,
        tuus_def: validation.tuus_def,
        json_struct_field_keys: validation
            .json_struct_field_keys
            .iter()
            .map(|(def, keys)| {
                (
                    *def,
                    keys.iter()
                        .map(|(key, value)| (*key, value.clone()))
                        .collect(),
                )
            })
            .collect(),
        variant_parents: validation
            .variant_parents
            .iter()
            .map(|(variant, parent)| (*variant, *parent))
            .collect(),
        enum_variants: validation
            .enum_variants
            .iter()
            .map(|(enum_def, variants)| (*enum_def, variants.clone()))
            .collect(),
        variant_positions: validation
            .variant_positions
            .iter()
            .map(|(variant, position)| (*variant, *position))
            .collect(),
        variant_fields: validation
            .variant_fields
            .iter()
            .map(|(def, fields)| (*def, fields.iter().map(|(name, ty)| (*name, *ty)).collect()))
            .collect(),
        closure_environments,
        ad_routes: validation
            .ad_routes
            .iter()
            .map(|(route, def)| (route.clone(), *def))
            .collect(),
    }
}

/// Replace the context's carried metadata fields, leaving all other context fields unchanged.
/// Intended for a fresh context backed by the image's matching type table and interner, before
/// validation or execution. This is replacement, not union: an empty carrier clears these facts.
/// No identities are remapped or checked, and duplicate closure IDs keep their last vector entry.
/// Cached variant positions are copied as supplied; `ValidatedMir::new`, not this helper, rebuilds
/// them from `enum_variants`. Existing layouts, signatures, and borrowed arenas are untouched.
pub(super) fn apply_validation_metadata(
    context: &mut radix_mir::MirValidationContext<'_>,
    metadata: &FmirValidationMetadata,
) {
    context.struct_fields = metadata
        .struct_fields
        .iter()
        .map(|(def, fields)| (*def, fields.iter().map(|(name, ty)| (*name, *ty)).collect()))
        .collect();
    context.struct_field_order = metadata
        .struct_field_order
        .iter()
        .map(|(def, order)| (*def, order.clone()))
        .collect();
    context.variant_field_order = metadata
        .variant_field_order
        .iter()
        .map(|(def, order)| (*def, order.clone()))
        .collect();
    context.display_names = metadata.display_names.clone().into_iter().collect();
    context.display_tokens = metadata.display_tokens.clone();
    context.struct_type_params = metadata
        .struct_type_params
        .iter()
        .map(|(def, params)| (*def, params.clone()))
        .collect();
    context.struct_contracts = metadata
        .struct_contracts
        .iter()
        .map(|(def, contracts)| (*def, contracts.iter().copied().collect()))
        .collect();
    context.enum_type_params = metadata
        .enum_type_params
        .iter()
        .map(|(def, params)| (*def, params.clone()))
        .collect();
    context.optional_struct_fields = metadata
        .optional_struct_fields
        .iter()
        .map(|(def, fields)| (*def, fields.iter().copied().collect()))
        .collect();
    context.nullable_struct_fields = metadata
        .nullable_struct_fields
        .iter()
        .map(|(def, fields)| (*def, fields.iter().copied().collect()))
        .collect();
    context.mutable_struct_fields = metadata
        .mutable_struct_fields
        .iter()
        .map(|(def, fields)| (*def, fields.iter().copied().collect()))
        .collect();
    context.opaque_structs = metadata.opaque_structs.iter().copied().collect();
    context.sermo_def = metadata.sermo_def;
    context.meus_def = metadata.meus_def;
    context.tuus_def = metadata.tuus_def;
    context.json_struct_field_keys = metadata
        .json_struct_field_keys
        .iter()
        .map(|(def, keys)| {
            (
                *def,
                keys.iter()
                    .map(|(key, value)| (*key, value.clone()))
                    .collect(),
            )
        })
        .collect();
    context.variant_parents = metadata
        .variant_parents
        .iter()
        .map(|(variant, parent)| (*variant, *parent))
        .collect();
    context.enum_variants = metadata
        .enum_variants
        .iter()
        .map(|(enum_def, variants)| (*enum_def, variants.clone()))
        .collect();
    context.variant_positions = metadata
        .variant_positions
        .iter()
        .map(|(variant, position)| (*variant, *position))
        .collect();
    context.variant_fields = metadata
        .variant_fields
        .iter()
        .map(|(def, fields)| (*def, fields.iter().map(|(name, ty)| (*name, *ty)).collect()))
        .collect();
    context.closure_environments = metadata
        .closure_environments
        .iter()
        .map(|environment| (environment.id, environment.clone()))
        .collect();
    context.ad_routes = metadata
        .ad_routes
        .iter()
        .map(|(route, def)| (route.clone(), *def))
        .collect();
}

/// Clone validated lowering into an owned in-memory image, retaining validation side tables.
/// `prepared` and `lowered` must come from the same package preparation. `format` labels later
/// diagnostics and `diagnostic_path` labels the returned image; this function does not encode
/// bytes. The product seam supplies an optional device section and owns that callback's effects.
/// After the callback, only a present device section triggers source-file reads, in `source_paths`
/// order. Hashes describe bytes at construction time, without checking them against analysis;
/// a reconstructed package with no device section need not have files at its recorded paths.
/// The copied program and metadata are not revalidated here.
///
/// # Errors
/// Returns device-builder diagnostics or a source-hash read failure against the entry path.
pub(super) fn fmir_package_image_from_lowered(
    prepared: &PreparedPackageMir<'_>,
    lowered: &LoweredMirUnit<'_>,
    diagnostic_path: PathBuf,
    format: FmirPackageImageFormat,
    seams: &MirSeams,
) -> Result<FmirPackageImage, Vec<Diagnostic>> {
    // Device policy belongs to the product seam, not to the portable-image constructor.
    let device = (seams.device_section_builder)(prepared, lowered, &diagnostic_path)?;
    // Device identities include source hashes. Ordinary in-memory execution needs only MIR and
    // arenas, so avoid requiring on-disk files for reconstructed FHIR packages without a payload.
    let source_hashes = if device.is_some() {
        prepared
            .source_paths
            .iter()
            .map(|path| fs::read(path).map(|bytes| fnv64_hex(&bytes)))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| {
                vec![mir_diag(
                    &prepared.entry_path,
                    format!("could not read source identity: {error}"),
                )]
            })?
    } else {
        Vec::new()
    };
    let (types, interner) = snapshot_context(lowered);
    Ok(FmirPackageImage {
        device_mode: prepared.device_mode,
        device_function_metadata: retained_device_function_metadata(lowered),
        diagnostic_path,
        format,
        runtime_requirements: prepared.runtime_requirements.clone(),
        exit_code: prepared.cli_exit_code,
        types,
        interner,
        program: lowered.validated.program().clone(),
        device,
        source_hashes,
        validation: snapshot_validation_metadata(lowered.validated.validation()),
    })
}

#[cfg(feature = "interpreter")]
/// Rebuild and validate an owned image, then run its explicit entry with the supplied host policy.
/// CLI arguments were planned before lowering. The device section is not dispatched here; route
/// selection must happen before this call.
/// `image` must carry coherent, in-bounds MIR and metadata handles plus byte-distinct interner
/// strings in symbol order. Reconstruction does not reject duplicate strings before interning
/// them, which would compact IDs. Validation uses `ValidatedMir::new`, not a device-role-aware
/// constructor; `device_function_metadata` is not reapplied as a role-validation gate.
///
/// A normal integer entry result requests host exit after the runner accepts it as an exit code
/// in `0..=255`; other successful results apply `image.exit_code` when present. `None` returns
/// normally. No execution limits or dispatcher are installed here. Host exit/abort can terminate or
/// panic, uncaught.
///
/// # Errors
/// Returns unknown-runtime-requirement, type-snapshot, validation, or runner diagnostics.
/// Setup gates run before the entry; runtime diagnostics do not trigger the stored successful-exit
/// fallback. Requirement recognition checks catalog names, not whether this host grants those
/// capabilities. Validation
/// diagnostics retain messages only; runner diagnostics also retain the process-exit class.
///
/// # Panics
/// Invalid program or metadata type/symbol references can panic when validation
/// indexes an arena. Host exit/abort panics propagate; this function does not catch them.
pub(super) fn run_fmir_package_image<H: Host + ?Sized>(
    image: FmirPackageImage,
    host: &mut H,
    kernel_policy: RunnerKernelPolicy,
) -> Result<(), Vec<Diagnostic>> {
    // Refuse unknown declarations before validating and running the program.
    check_fmir_runtime_requirements(&image)?;
    let types = TypeTable::from_snapshot(image.types).map_err(|error| {
        vec![
            mir_issue_diag(
                &image.diagnostic_path,
                "fmir_image_type_metadata_invalid",
                format!(
                    "could not load {} type metadata: {error}",
                    image.format.label()
                ),
            )
            .with_arg("format", image.format.label()),
        ]
    })?;
    let interner = radix_module::lexer::Interner::from_strings(image.interner);
    let mut validation = radix_mir::MirValidationContext::new(&types);
    validation.interner = radix_mir::MirInterner::Borrowed(&interner);
    apply_validation_metadata(&mut validation, &image.validation);
    let validated =
        radix_mir::ValidatedMir::new(image.program.clone(), validation).map_err(|errors| {
            errors
                .into_iter()
                .map(|error| mir_diag(&image.diagnostic_path, error.message))
                .collect::<Vec<_>>()
        })?;
    run_entry_with_process_exit(&validated, host, kernel_policy)
        .map_err(|errors| runner_diagnostics(&image.diagnostic_path, errors))?;
    if let Some(code) = image.exit_code {
        host.exit(code);
    }
    Ok(())
}

#[cfg(feature = "interpreter")]
/// Run an image with diagnostic statistics, preserving the distinction between setup and runtime.
/// Uses the reconstruction, validation, host-effect, and kernel-policy contracts of
/// `run_fmir_package_image`. Once the runner starts, `PackageRunStats::result` retains runtime
/// diagnostics beside the summary instead of returning them as the outer error.
///
/// On a successful run an integer return value is truncated to `i32` for host exit; unlike the
/// unmetered runner path, this statistics path does not enforce the runner's `0..=255` exit-code
/// range. Other return values use the stored exit code if present. Failed runs do neither. Host
/// nonreturning calls and panics still propagate, so not every started execution returns
/// statistics to its caller.
///
/// # Errors
/// Returns requirement, type, validation, or runner-setup diagnostics without a summary.
/// Recorded runtime failures instead inhabit the returned statistics carrier.
///
/// # Panics
/// The arena coherence preconditions and uncaught host-panic behavior of
/// `run_fmir_package_image` also apply here.
pub(super) fn run_fmir_package_image_with_stats<H: Host + ?Sized>(
    image: FmirPackageImage,
    host: &mut H,
    kernel_policy: RunnerKernelPolicy,
) -> Result<PackageRunStats, Vec<Diagnostic>> {
    // Match the unmetered setup gates: statistics describe execution, not artifact admission.
    check_fmir_runtime_requirements(&image)?;
    let types = TypeTable::from_snapshot(image.types).map_err(|error| {
        vec![
            mir_issue_diag(
                &image.diagnostic_path,
                "fmir_image_type_metadata_invalid",
                format!(
                    "could not load {} type metadata: {error}",
                    image.format.label()
                ),
            )
            .with_arg("format", image.format.label()),
        ]
    })?;
    let interner = radix_module::lexer::Interner::from_strings(image.interner);
    let mut validation = radix_mir::MirValidationContext::new(&types);
    validation.interner = radix_mir::MirInterner::Borrowed(&interner);
    apply_validation_metadata(&mut validation, &image.validation);
    let validated =
        radix_mir::ValidatedMir::new(image.program.clone(), validation).map_err(|errors| {
            errors
                .into_iter()
                .map(|error| mir_diag(&image.diagnostic_path, error.message))
                .collect::<Vec<_>>()
        })?;
    let outcome = run_entry_with_stats_and_kernel_policy(&validated, host, kernel_policy)
        .map_err(|errors| runner_diagnostics(&image.diagnostic_path, errors))?;
    let result = outcome
        .result
        .map_err(|errors| runner_diagnostics(&image.diagnostic_path, errors));
    if result.is_ok() {
        // Prefer the evaluated entry result over the planned constant: a computed integer
        // exit expression is authoritative. Images with a unit-returning entry still need the
        // stored constant as their successful-exit fallback.
        if let Some(radix_mir_values::Value::Int(code)) = outcome.return_value {
            #[allow(clippy::cast_possible_truncation)]
            let exit_code = code as i32;
            host.exit(exit_code);
        } else if let Some(code) = image.exit_code {
            host.exit(code);
        }
    }
    Ok(PackageRunStats {
        stats: outcome.stats,
        result,
        timing: super::MirPreparationTiming::default(),
    })
}

impl FmirPackageImageFormat {
    /// Stable human-readable format label used in diagnostic messages and structured arguments.
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Source => "source-built FMIR",
        }
    }
}

/// Snapshot type entries and interner strings in their existing ID order.
/// Reconstruct them together: MIR and carried metadata retain numerical type/symbol references.
/// An absent validation interner produces an empty string vector, not synthesized symbol names;
/// this helper does not prove that such an image can execute. Present strings are already unique
/// by interner construction; do not sort or deduplicate them during transport.
pub(super) fn snapshot_context(lowered: &LoweredMirUnit<'_>) -> (TypeTableSnapshot, Vec<String>) {
    (
        lowered.validated.validation().types.snapshot(),
        lowered
            .validated
            .validation()
            .interner
            .as_interner()
            .map(|interner| interner.strings().to_vec())
            .unwrap_or_default(),
    )
}

/// Copy only provenance rows whose function IDs survive in the program being packaged.
///
/// Composition borrows provenance alongside generic templates and can remove inlined private
/// variants without mutating that history map. Keeping their stale rows would make the codec
/// reject references to absent functions. This filters keys only: parent identities are unchanged,
/// and missing required provenance is not synthesized. Codec admission checks those relationships.
fn retained_device_function_metadata(
    lowered: &LoweredMirUnit<'_>,
) -> radix_mir::device::MirDeviceFunctionMetadataMap {
    let retained: HashSet<_> = lowered
        .validated
        .program()
        .functions
        .iter()
        .map(|function| function.id)
        .collect();
    lowered
        .device_function_metadata
        .iter()
        .filter(|(id, _)| retained.contains(id))
        .map(|(&id, &row)| (id, row))
        .collect()
}

#[cfg(test)]
#[path = "image_test.rs"]
mod tests;
