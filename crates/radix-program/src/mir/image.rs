//! Bridge prepared package MIR to in-memory images, FMIR wire images, and interpreter execution.
//!
//! `driver.rs` supplies a matched `PreparedPackageMir`/`LoweredMirUnit` pair after package linking
//! and validation. Construction snapshots the merged type table and interner without renumbering
//! their IDs. Source-built images also carry selected validation side tables in memory; text and
//! binary wire images do not serialize those tables. Device-function provenance is a separate
//! side table retained in both forms. `radix-mir-fmir` owns schemas, codecs, outer admission, and
//! device/provenance checks, not package preparation or execution-context reconstruction.
//!
//! Loading consumes supplied text or bytes and returns an owned `FmirPackageImage`, not a
//! validation token. Running checks declared runtime names, rebuilds the arenas, binds runtime CLI
//! operands, installs carried metadata, and validates the patched program before interpreting it.
//! Decode success alone does not establish type-table integrity or executable MIR. Consumers must
//! keep MIR handles in bounds and interner strings unique and in symbol order; these routines do
//! not turn every malformed handle into a diagnostic. Ordinary execution validation does not
//! reapply the separate device-role survivor checks.
//!
//! Source identity construction reads current package files, not a saved analysis snapshot.
//! Encoders return strings/bytes without writing them; loaders use paths only for diagnostics.
//! Product callbacks may have their own effects. Execution uses the supplied `Host` and kernel
//! policy, so it can perform host effects or request nonreturning exit/abort. Recoverable failures
//! become file-attributed diagnostics; arena-index panics, host panics, and termination are not
//! caught. `routes.rs` owns image file I/O and host/device route selection, including device
//! execution outside this runner.

#[cfg_attr(not(feature = "interpreter"), allow(unused_imports))]
use super::{
    DefId, Diagnostic, FMIR_TARGET_NAME, FMIR_TEXT_TARGET_NAME, FmirBinaryImageFile,
    FmirDeviceSection, FmirImageError, FmirPackageImage, FmirPackageImageFormat,
    FmirTextCliSection, FmirTextImageFile, FmirTextProgramSection, FmirTextRuntimeSection,
    FmirTextSourcesSection, FmirTextToolchainSection, FmirTextTypesSection, HashMap, HashSet, Host,
    LoweredMirUnit, MirClosureEnvironment, MirProgram, MirSeams, MirType,
    PACKAGE_MIR_ARTIFACT_VERSION, PackageRunStats, Path, PathBuf, PreparedPackageMir, Symbol,
    TypeTable, TypeTableSnapshot, bind_fmir_text_runtime_cli, check_fmir_runtime_requirements,
    decode_binary_image, decode_text_image, encode_binary_image, encode_text_image, fnv64_hex, fs,
    mir_diag, mir_issue_diag, relative_or_display, source_identity,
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
/// Source-built images copy these facts from validated lowering. Text/binary FMIR codecs do not
/// serialize them, so decoded images receive `Default`: empty maps, sets, vectors, and display
/// attribution. Empty metadata means no facts were carried, not that missing declarations may be
/// inferred. Programs requiring aggregate, closure, or intrinsic-receiver metadata can therefore
/// fail revalidation.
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
        entry_function: "run_entry".to_owned(),
        runtime_requirements: prepared.runtime_requirements.clone(),
        cli: prepared.fmir_text_cli.clone(),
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
/// Runtime CLI binding may read `Host::argumenta` and patch the program/interner before validation.
/// The serialized entry name selects CLI patching; the runner independently locates its explicit
/// entry. The device section is not dispatched here; route selection must happen before this call.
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
/// Returns unknown-runtime-requirement, type-snapshot, CLI-binding, validation, or runner
/// diagnostics. The first four gates run before the entry, but CLI binding can already query host
/// arguments; runtime diagnostics do not trigger the stored successful-exit fallback. Requirement
/// recognition checks catalog names, not whether this host grants those capabilities. Validation
/// diagnostics retain messages only; runner diagnostics also retain the process-exit class.
///
/// # Panics
/// Invalid program or metadata type/symbol references can panic when validation or CLI binding
/// indexes an arena. Host exit/abort panics propagate; this function does not catch them.
pub(super) fn run_fmir_package_image<H: Host + ?Sized>(
    mut image: FmirPackageImage,
    host: &mut H,
    kernel_policy: RunnerKernelPolicy,
) -> Result<(), Vec<Diagnostic>> {
    // Refuse unknown declarations before CLI binding can query the host's process arguments.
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
    let mut interner = radix_module::lexer::Interner::from_strings(image.interner);
    bind_fmir_text_runtime_cli(
        &mut image.program,
        image.cli.as_ref(),
        &image.entry_function,
        &mut interner,
        host,
        &image.diagnostic_path,
    )?;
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
/// Uses the reconstruction, CLI binding, validation, host-effect, and kernel-policy contracts of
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
/// Returns requirement, type, CLI, validation, or runner-setup diagnostics without a summary.
/// Recorded runtime failures instead inhabit the returned statistics carrier.
///
/// # Panics
/// The arena coherence preconditions and uncaught host-panic behavior of
/// `run_fmir_package_image` also apply here.
pub(super) fn run_fmir_package_image_with_stats<H: Host + ?Sized>(
    mut image: FmirPackageImage,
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
    let mut interner = radix_module::lexer::Interner::from_strings(image.interner);
    bind_fmir_text_runtime_cli(
        &mut image.program,
        image.cli.as_ref(),
        &image.entry_function,
        &mut interner,
        host,
        &image.diagnostic_path,
    )?;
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
        // Prefer the evaluated entry result over the serialized constant: a computed integer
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
            Self::FmirText => "fmir-text",
            Self::Fmir => "fmir",
        }
    }
}

/// Snapshot type entries and interner strings in their existing ID order for all image formats.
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

/// Common wire-image sections shared by text and binary packaging, excluding the MIR payload.
/// This is not the in-memory validation-metadata carrier. Conversion into either schema moves
/// the same fields without admission or semantic checks; `fmir_image_header` is the producer.
pub(super) struct FmirImageHeader {
    /// Provenance for retained program functions, sorted by function ID for wire output.
    /// An empty vector records no device-function provenance; decoding checks required coverage.
    device_function_metadata: Vec<radix_mir_fmir::FmirDeviceFunctionMetadata>,
    /// Exact outer schema version, independent of device and artifact section versions.
    version: u32,
    /// Canonical text/binary format tag, checked by the corresponding decoder.
    target: String,
    /// Stored relocation root (`.`), not the path supplied to read source files.
    package_root: String,
    /// Entry source path relative to the package root where possible, for artifact provenance.
    entry: String,
    /// Serialized CLI-patching entry name, currently `run_entry`.
    entry_function: String,
    /// Producer version required to match the expected toolchain when decoding, together with
    /// the device mode under which function provenance was established.
    toolchain: FmirTextToolchainSection,
    /// Declared host/kernel requirement names, checked separately before execution.
    runtime: FmirTextRuntimeSection,
    /// Source paths and hashes sorted by stored filename, regardless of input traversal order.
    sources: FmirTextSourcesSection,
    /// Deferred CLI operand schema; `None` leaves the program's entry arguments as prepared.
    cli: Option<FmirTextCliSection>,
    /// Successful-exit fallback when the entry returns no integer; `None` requests no fallback.
    exit_code: Option<i32>,
    /// Type arena snapshot retaining MIR's numerical type IDs.
    types: FmirTextTypesSection,
    /// Strings in symbol-ID order; empty when lowering supplied no interner.
    interner: Vec<String>,
    /// Product-built device payload; `None` carries no device program or selection.
    device: Option<FmirDeviceSection>,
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

/// Build the shared wire envelope from a matching prepared package and validated lowering.
///
/// `target` must be the text or binary codec's canonical tag; it is copied without checking.
/// `package_root` controls lexical path display, not containment or filesystem resolution. Every
/// recorded source path is read even without a device section. Hashes describe current bytes;
/// equality with the sources used for analysis is not checked. Source records are sorted by stored
/// path, provenance rows by function ID, and arena entries retain their original ID order.
///
/// Source reads precede the product device callback, so a read failure prevents that callback.
/// No image file is written and no MIR or device admission is performed here. The returned header
/// omits in-memory validation metadata; attach the program with the corresponding conversion.
///
/// # Errors
/// Returns the first source-read failure at its source path, or the device builder's diagnostics.
/// The callback receives the entry path as its diagnostic anchor and owns any additional effects.
pub(super) fn fmir_image_header(
    prepared: &PreparedPackageMir<'_>,
    lowered: &LoweredMirUnit<'_>,
    package_root: &Path,
    target: &str,
    seams: &MirSeams,
) -> Result<FmirImageHeader, Vec<Diagnostic>> {
    let mut sources = prepared
        .source_paths
        .iter()
        .map(|path| source_identity(path, package_root))
        .collect::<Result<Vec<_>, _>>()?;
    sources.sort_by(|left, right| left.file.cmp(&right.file));
    // Wire images always record source provenance; device payload admission remains the codec's
    // responsibility on load, after the product has chosen what optional payload to construct.
    let device = (seams.device_section_builder)(prepared, lowered, &prepared.entry_path)?;
    let (types, interner) = snapshot_context(lowered);
    let mut device_function_metadata: Vec<_> = retained_device_function_metadata(lowered)
        .into_iter()
        .map(
            |(function, metadata)| radix_mir_fmir::FmirDeviceFunctionMetadata {
                function,
                metadata,
            },
        )
        .collect();
    device_function_metadata.sort_by_key(|row| row.function);
    Ok(FmirImageHeader {
        device_function_metadata,
        version: PACKAGE_MIR_ARTIFACT_VERSION,
        target: target.to_owned(),
        package_root: ".".to_owned(),
        entry: relative_or_display(package_root, &prepared.entry_path),
        entry_function: "run_entry".to_owned(),
        toolchain: FmirTextToolchainSection {
            device_mode: prepared.device_mode,
            faber_cli_version: seams.toolchain_version.to_owned(),
        },
        runtime: FmirTextRuntimeSection {
            requirement: prepared.runtime_requirements.clone(),
        },
        sources: FmirTextSourcesSection { source: sources },
        cli: prepared.fmir_text_cli.clone(),
        exit_code: prepared.cli_exit_code,
        types: FmirTextTypesSection { table: types },
        interner,
        device,
    })
}

impl FmirImageHeader {
    /// Attach already-serialized MIR JSON without parsing it; the text codec wraps it in TOML.
    /// The caller must serialize the program whose arenas and provenance supplied this header.
    /// This does not change a header's target tag or check that it is the text-format tag.
    fn into_text_image(self, json: String) -> FmirTextImageFile {
        let FmirImageHeader {
            device_function_metadata,
            version,
            target,
            package_root,
            entry,
            entry_function,
            toolchain,
            runtime,
            sources,
            cli,
            exit_code,
            types,
            interner,
            device,
        } = self;
        FmirTextImageFile {
            device_function_metadata,
            version,
            target,
            package_root,
            entry,
            entry_function,
            toolchain,
            runtime,
            sources,
            cli,
            exit_code,
            types,
            interner,
            program: FmirTextProgramSection { json },
            device,
        }
    }

    /// Attach owned MIR directly so the binary codec can serialize its structure without JSON.
    /// The program must match this header's arenas and provenance. No validation or target-tag
    /// correction occurs here; using a text header still produces a binary carrier with that tag.
    fn into_binary_image(self, program: MirProgram) -> FmirBinaryImageFile {
        let FmirImageHeader {
            device_function_metadata,
            version,
            target,
            package_root,
            entry,
            entry_function,
            toolchain,
            runtime,
            sources,
            cli,
            exit_code,
            types,
            interner,
            device,
        } = self;
        FmirBinaryImageFile {
            device_function_metadata,
            version,
            target,
            package_root,
            entry,
            entry_function,
            toolchain,
            runtime,
            sources,
            cli,
            exit_code,
            types,
            interner,
            program,
            device,
        }
    }
}

/// Encode a prepared package as TOML containing pretty-printed MIR JSON.
/// Requires a matched preparation/lowering pair and readable source paths. `package_root` makes
/// stored paths relative where possible; sources outside it remain eligible and use whole paths.
/// Includes shared header/type/interner/device/provenance sections, but not
/// `FmirValidationMetadata`. Returns text to the route for writing; encoding does not revalidate
/// the lowered program.
///
/// # Errors
/// Returns MIR JSON serialization, source-read/device-builder, or outer TOML encoding diagnostics.
pub(super) fn package_fmir_text_image(
    prepared: &PreparedPackageMir<'_>,
    lowered: &LoweredMirUnit<'_>,
    package_root: &Path,
    seams: &MirSeams,
) -> Result<String, Vec<Diagnostic>> {
    let program_json =
        serde_json::to_string_pretty(&lowered.validated.program()).map_err(|error| {
            vec![mir_diag(
                &prepared.entry_path,
                format!("could not encode fmir-text program: {error}"),
            )]
        })?;
    let image = fmir_image_header(
        prepared,
        lowered,
        package_root,
        FMIR_TEXT_TARGET_NAME,
        seams,
    )?
    .into_text_image(program_json);
    encode_text_image(&image).map_err(|error| {
        vec![mir_diag(
            &prepared.entry_path,
            format!("could not encode fmir-text image: {error}"),
        )]
    })
}

/// Encode a prepared package as postcard bytes carrying the MIR structure directly.
/// Has the same matching-input, source-read, and metadata-omission contract as text packaging;
/// the format tag and program encoding differ. Returns bytes without writing an image file.
///
/// # Errors
/// Returns shared-header diagnostics or entry-attributed postcard encoding failures.
pub(super) fn package_fmir_binary_image(
    prepared: &PreparedPackageMir<'_>,
    lowered: &LoweredMirUnit<'_>,
    package_root: &Path,
    seams: &MirSeams,
) -> Result<Vec<u8>, Vec<Diagnostic>> {
    let image = fmir_image_header(prepared, lowered, package_root, FMIR_TARGET_NAME, seams)?
        .into_binary_image(lowered.validated.program().clone());
    encode_binary_image(&image).map_err(|error| {
        vec![mir_diag(
            &prepared.entry_path,
            format!("could not encode fmir image: {error}"),
        )]
    })
}

/// Owned execution payload extracted after format decoding/admission, before semantic validation.
/// Version, target, toolchain, and source filenames are intentionally discarded here. Source hash
/// strings retain wire order for device identity; their files are not opened or rehashed on load.
/// Neither conversion supplies the validation side tables absent from the wire schemas. These
/// conversions alone do not enforce admission: their input must come from the matching decoder.
/// Duplicate provenance keys would keep the last row; production decoders reject them first.
pub(super) struct FmirImagePayload {
    /// Producer's device mode, retained separately from the optional device payload.
    device_mode: radix_types::DeviceMode,
    /// Program-function provenance already checked by the production codec, not an MIR proof.
    device_function_metadata: radix_mir::device::MirDeviceFunctionMetadataMap,
    /// Name used by CLI record patching, not the runner's explicit-entry discovery mechanism.
    entry_function: String,
    /// Unchecked runtime requirement declarations; empty means none are declared.
    runtime_requirement: Vec<String>,
    /// Wire strings in symbol-ID order; reconstruction is deferred until execution.
    interner: Vec<String>,
    /// Runtime operand binding schema; `None` performs no image-level CLI patching.
    cli: Option<FmirTextCliSection>,
    /// Successful-exit fallback; `None` requests no fallback host exit.
    exit_code: Option<i32>,
    /// Wire type entries not yet checked by `TypeTable::from_snapshot`.
    types: TypeTableSnapshot,
    /// Nested JSON or binary-deserialized MIR, neither execution-validated here.
    program: FmirImageProgram,
    /// Codec-admitted device section, or `None` when no device payload was recorded.
    device: Option<FmirDeviceSection>,
    /// Stored hashes in wire source order, not recomputed from the filesystem on load.
    source_hashes: Vec<String>,
}

/// Format-dependent MIR payload at the boundary between codec admission and image assembly.
/// Neither variant is a validated execution token.
pub(super) enum FmirImageProgram {
    /// Text-image program requiring an owned JSON decode into `MirProgram`; `json` holds the raw
    /// program JSON extracted from the admitted outer TOML envelope. The codec may already have
    /// parsed it temporarily to check device-function provenance, without retaining that program.
    Text { json: String },
    /// MIR already structurally deserialized by the binary codec, not semantically validated.
    Binary(MirProgram),
}

impl From<FmirTextImageFile> for FmirImagePayload {
    /// Preserve wire arena order and source hashes while deferring the nested JSON decode.
    fn from(image: FmirTextImageFile) -> Self {
        Self {
            device_mode: image.toolchain.device_mode,
            device_function_metadata: image
                .device_function_metadata
                .into_iter()
                .map(|row| (row.function, row.metadata))
                .collect(),
            entry_function: image.entry_function,
            runtime_requirement: image.runtime.requirement,
            interner: image.interner,
            cli: image.cli,
            exit_code: image.exit_code,
            types: image.types.table,
            program: FmirImageProgram::Text {
                json: image.program.json,
            },
            device: image.device,
            source_hashes: image
                .sources
                .source
                .iter()
                .map(|identity| identity.hash.clone())
                .collect(),
        }
    }
}

impl From<FmirBinaryImageFile> for FmirImagePayload {
    /// Preserve wire arena order and source hashes with the already-deserialized MIR payload.
    fn from(image: FmirBinaryImageFile) -> Self {
        Self {
            device_mode: image.toolchain.device_mode,
            device_function_metadata: image
                .device_function_metadata
                .into_iter()
                .map(|row| (row.function, row.metadata))
                .collect(),
            entry_function: image.entry_function,
            runtime_requirement: image.runtime.requirement,
            interner: image.interner,
            cli: image.cli,
            exit_code: image.exit_code,
            types: image.types.table,
            program: FmirImageProgram::Binary(image.program),
            device: image.device,
            source_hashes: image
                .sources
                .source
                .iter()
                .map(|identity| identity.hash.clone())
                .collect(),
        }
    }
}

/// Assemble an owned image after a caller-supplied format decoder performs wire admission.
/// `decode` must check outer version/target/toolchain, optional device sections, and function
/// provenance. This helper only maps its errors, materializes text MIR from JSON, and supplies
/// empty validation metadata. `path` labels diagnostics and the returned image; it is never opened.
/// `format` and `style` must agree with the decoder; no cross-check repairs mismatched labels.
/// The supplied closure owns any effects; the production text/binary decoders are memory-only.
///
/// # Errors
/// Returns mapped codec/admission diagnostics or malformed nested MIR JSON. Type-snapshot,
/// runtime-requirement, entry, and semantic MIR checks are deferred until consumption.
pub(super) fn load_fmir_image_with<D>(
    path: &Path,
    format: FmirPackageImageFormat,
    style: &FmirImageErrorStyle,
    decode: D,
) -> Result<FmirPackageImage, Vec<Diagnostic>>
where
    D: FnOnce() -> Result<FmirImagePayload, FmirImageError>,
{
    // A text decoder may parse JSON for provenance checks but returns only its wire string.
    // Materialize the owned program here so both formats converge on one unvalidated carrier.
    let payload = decode().map_err(|error| fmir_image_decode_error(error, path, style))?;
    let FmirImagePayload {
        device_function_metadata,
        device_mode,
        entry_function,
        runtime_requirement,
        interner,
        cli,
        exit_code,
        types,
        program,
        device,
        source_hashes,
    } = payload;
    let program = match program {
        FmirImageProgram::Text { json } => serde_json::from_str(&json).map_err(|error| {
            vec![
                mir_diag(
                    path,
                    format!("could not decode fmir-text MIR program: {error}"),
                )
                .with_arg("detail", error.to_string()),
            ]
        })?,
        FmirImageProgram::Binary(program) => program,
    };
    Ok(FmirPackageImage {
        device_mode,
        device_function_metadata,
        diagnostic_path: path.to_path_buf(),
        format,
        entry_function,
        runtime_requirements: runtime_requirement,
        interner,
        cli,
        exit_code,
        types,
        program,
        device,
        source_hashes,
        validation: FmirValidationMetadata::default(),
    })
}

/// Format-specific wording and issue keys for mapping the shared codec error surface.
/// Text and binary loaders select different parse wording and outer-version issues. Device,
/// provenance, and section failures use the same mapping regardless of the outer format.
pub(super) struct FmirImageErrorStyle {
    /// Format label embedded in message text: `fmir-text` or `fmir`.
    label: &'static str,
    /// Parse-arm verb: `parse` (text) vs `decode` (binary).
    parse_verb: &'static str,
    /// Named issue for parse errors; `None` emits a plain diagnostic with only `detail`.
    /// Text supplies a parse issue while binary currently does not.
    parse_issue: Option<&'static str>,
    /// Issue code for the unsupported-version arm.
    version_issue: &'static str,
}

/// Convert one codec/admission failure to a one-element, path-attributed diagnostic vector.
/// Preserve variant-specific named arguments so callers need not parse localized prose. Parse
/// and outer-version issues come from `style`; provenance and device/section issues use fixed
/// names where the corresponding match arm supplies one. Other arms remain plain package
/// diagnostics with named details. This reports codec failures, not additional admission; it
/// performs no source reads, diagnostic rendering, or process exit.
pub(super) fn fmir_image_decode_error(
    error: FmirImageError,
    path: &Path,
    style: &FmirImageErrorStyle,
) -> Vec<Diagnostic> {
    match error {
        FmirImageError::FunctionMetadataInvalid { detail } => vec![mir_issue_diag(path, "fmir_image_function_metadata_invalid", detail.clone()).with_arg("detail", detail)],
        FmirImageError::Parse(detail) => match style.parse_issue {
            Some(issue) => vec![mir_issue_diag(
                path,
                issue,
                format!(
                    "could not {} {} image: {detail}",
                    style.parse_verb, style.label
                ),
            )
            .with_arg("detail", detail)],
            None => vec![mir_diag(
                path,
                format!(
                    "could not {} {} image: {detail}",
                    style.parse_verb, style.label
                ),
            )
            .with_arg("detail", detail)],
        },
        FmirImageError::VersionMismatch { actual, expected } => vec![mir_issue_diag(
            path,
            style.version_issue,
            format!(
                "unsupported {} image version {actual}; expected {expected}",
                style.label
            ),
        )
        .with_arg("actual", actual.to_string())
        .with_arg("expected", expected.to_string())],
        FmirImageError::TargetMismatch { found, expected } => vec![
            mir_diag(
                path,
                format!("{} image target must be `{expected}`", style.label),
            )
            .with_arg("found", found)
            .with_arg("expected", expected),
        ],
        FmirImageError::ToolchainMismatch { found, expected } => vec![mir_diag(
            path,
            format!(
                "unsupported {} image toolchain {found}; expected {expected}",
                style.label
            ),
        )
        .with_arg("found", found)
        .with_arg("expected", expected)],
        FmirImageError::ArtifactDigestMismatch {
            backend,
            field,
            stored,
            computed,
        } => vec![mir_diag(
            path,
            format!(
                "{} image device artifact `{backend}` digest `{field}` mismatch (stored {stored}, recomputed {computed})",
                style.label
            ),
        )
        .with_arg("backend", backend)
        .with_arg("field", field)
        .with_arg("stored", stored)
        .with_arg("computed", computed)],
        FmirImageError::CompilerInputProvenance { backend, detail } => vec![mir_diag(
            path,
            format!(
                "{} image device artifact `{backend}` provenance violation: {detail}",
                style.label
            ),
        )
        .with_arg("backend", backend)
        .with_arg("detail", detail)],
        FmirImageError::NonAdmittedTargetFeature { feature } => vec![mir_diag(
            path,
            format!(
                "{} image device artifact requires unknown target feature `{feature}`",
                style.label
            ),
        )
        .with_arg("feature", feature)],
        FmirImageError::TargetIdMismatch {
            backend,
            target,
            expected,
        } => vec![mir_diag(
            path,
            format!(
                "{} image device artifact `{backend}` declares target `{target}`; expected `{expected}`",
                style.label
            ),
        )
        .with_arg("backend", backend)
        .with_arg("target", target)
        .with_arg("expected", expected)],
        FmirImageError::AbsentArtifactForSelection { selection } => vec![mir_diag(
            path,
            format!(
                "{} image device selection `{selection}` names no declared artifact of that backend",
                style.label
            ),
        )
        .with_arg("selection", selection)],
        FmirImageError::ArtifactEncodingMismatch { backend, detail } => vec![mir_diag(
            path,
            format!(
                "{} image device artifact `{backend}` payload-encoding mismatch: {detail}",
                style.label
            ),
        )
        .with_arg("backend", backend)
        .with_arg("detail", detail)],
        FmirImageError::NonAdmittedArtifactBackend { backend } => vec![mir_diag(
            path,
            format!(
                "{} image device artifact backend `{backend}` is not a compiled-in leaf",
                style.label
            ),
        )
        .with_arg("backend", backend)],
        // ABI and reflection versions are separate admission gates. Preserve their own issue
        // names rather than collapsing them into the outer image-version failure.
        FmirImageError::ArtifactAbiVersionMismatch {
            backend,
            actual,
            accepted,
        } => vec![mir_issue_diag(
            path,
            "fmir_image_artifact_abi_version_unsupported",
            format!(
                "{} image device artifact `{backend}` declares ABI version {actual}; the accepted version is {accepted} — exact-match clean break",
                style.label
            ),
        )
        .with_arg("backend", backend)
        .with_arg("actual", actual.to_string())
        .with_arg("accepted", accepted.to_string())],
        FmirImageError::ArtifactReflectionVersionMismatch {
            backend,
            actual,
            expected,
        } => vec![mir_issue_diag(
            path,
            "fmir_image_artifact_reflection_version_unsupported",
            format!(
                "unsupported artifact reflection version {actual} for backend `{backend}`; expected {expected}"
            ),
        )
        .with_arg("backend", backend)
        .with_arg("actual", actual.to_string())
        .with_arg("expected", expected.to_string())],
        FmirImageError::IncompatibleArtifactCombination { backend, detail } => vec![
            mir_issue_diag(
                path,
                "fmir_image_artifact_combination_incompatible",
                format!(
                    "{} image device artifact `{backend}` combination is incompatible: {detail}",
                    style.label
                ),
            )
            .with_arg("backend", backend)
            .with_arg("detail", detail),
        ],
        FmirImageError::DuplicateRequiredFeature { feature } => vec![mir_issue_diag(
            path,
            "fmir_image_artifact_duplicate_required_feature",
            format!(
                "{} image device artifact declares target feature `{feature}` more than once — duplicate required features fail admission",
                style.label
            ),
        )
        .with_arg("feature", feature)],
        FmirImageError::DuplicateEntrypoint { entry } => vec![mir_issue_diag(
            path,
            "fmir_image_artifact_duplicate_entrypoint",
            format!(
                "{} image device artifact declares entrypoint `{entry}` more than once — duplicate entrypoint identities fail admission",
                style.label
            ),
        )
        .with_arg("entry", entry)],
        FmirImageError::NonAdmittedSelectedBackend { backend } => vec![mir_issue_diag(
            path,
            "fmir_image_selected_backend_unsupported",
            format!(
                "{} image device selection `{backend}` names an unknown backend — selection resolution fails closed (DDCP3-U0 preserve-until-selection)",
                style.label
            ),
        )
        .with_arg("backend", backend)],
        FmirImageError::DeviceProgramVersionMismatch { actual, expected } => vec![
            mir_issue_diag(
                path,
                "fmir_image_device_program_version_unsupported",
                format!("unsupported device-program wire version {actual}; expected {expected}"),
            )
            .with_arg("actual", actual.to_string())
            .with_arg("expected", expected.to_string()),
        ],
        FmirImageError::WireProgramInvalid { detail } => vec![mir_issue_diag(
            path,
            "fmir_image_device_program_invalid",
            format!("invalid device program in image: {detail}"),
        )
        .with_arg("detail", detail)],
        FmirImageError::ExecutorPlanSectionVersionMismatch { actual, expected } => vec![
            mir_issue_diag(
                path,
                "fmir_image_executor_plan_section_version_unsupported",
                format!("unsupported executor-plan section version {actual}; expected {expected}"),
            )
            .with_arg("actual", actual.to_string())
            .with_arg("expected", expected.to_string()),
        ],
        FmirImageError::ExecutorPlanSectionInvalid { detail } => vec![mir_issue_diag(
            path,
            "fmir_image_executor_plan_section_invalid",
            format!("invalid executor-plan section in image: {detail}"),
        )
        .with_arg("detail", detail)],
        // Distinguish malformed distributed plans from plans whose claimed identity or
        // equivalence does not match their delivered contents.
        FmirImageError::DistributedSectionVersionMismatch { actual, expected } => vec![
            mir_issue_diag(
                path,
                "fmir_image_distributed_section_version_unsupported",
                format!(
                    "unsupported distributed-section version {actual}; expected {expected}"
                ),
            )
            .with_arg("actual", actual.to_string())
            .with_arg("expected", expected.to_string()),
        ],
        FmirImageError::DistributedSectionInvalid { detail } => vec![mir_issue_diag(
            path,
            "fmir_image_distributed_section_invalid",
            format!("invalid distributed section in image: {detail}"),
        )
        .with_arg("detail", detail)],
        FmirImageError::DistributedSectionEquivalenceMismatch { detail } => vec![mir_issue_diag(
            path,
            "fmir_image_distributed_section_equivalence_mismatch",
            format!("distributed plan mismatch in image: {detail}"),
        )
        .with_arg("detail", detail)],
        FmirImageError::DistributedSectionHashMismatch {
            expected,
            recomputed,
        } => vec![mir_issue_diag(
            path,
            "fmir_image_distributed_section_hash_mismatch",
            format!(
                "distributed section logical-plan hash {expected} does not match the delivered plan (recomputed {recomputed})"
            ),
        )
        .with_arg("expected", expected)
        .with_arg("recomputed", recomputed)],
        // Session cadence has its own schema version, independent of the outer image and
        // device-program schemas; report that boundary rather than a generic parse failure.
        FmirImageError::SessionSectionVersionMismatch { actual, expected } => vec![
            mir_issue_diag(
                path,
                "fmir_image_session_section_version_unsupported",
                format!("unsupported session-section version {actual}; expected {expected}"),
            )
            .with_arg("actual", actual.to_string())
            .with_arg("expected", expected.to_string()),
        ],
        FmirImageError::SessionSectionInvalid { detail } => vec![mir_issue_diag(
            path,
            "fmir_image_session_section_invalid",
            format!("invalid session section in image: {detail}"),
        )
        .with_arg("detail", detail)],
    }
}

/// Decode supplied FMIR text into an owned, not-yet-execution-validated package image.
///
/// `text` is the TOML wire image containing nested MIR JSON, not a human-readable MIR dump.
/// `toolchain_version` is the expected producer version checked by the codec. `path` is used
/// only to attribute diagnostics and label the returned image: no file, manifest, or source
/// identity is read or rehashed. The codec checks the outer version before the complete TOML
/// schema, then checks the target, toolchain, optional device sections, and function provenance.
/// For provenance admission it attempts to parse MIR JSON: malformed JSON with nonempty provenance
/// is a named metadata failure; without provenance that parse failure is deferred to this loader.
/// This loader always decodes the JSON into the returned owned program after codec admission.
///
/// Success preserves wire arena order, CLI/runtime declarations, optional device data, and source
/// hashes, but carries empty in-memory validation metadata. It does not establish supported
/// runtime requirements, reconstructible types, a valid entry, or semantically valid MIR; the
/// execution route must rebuild the context, bind CLI arguments, and validate before running.
/// In particular, byte-distinct interner strings and in-bounds program handles remain producer
/// obligations rather than decoder guarantees.
///
/// # Errors
/// Returns path-attributed diagnostics for malformed TOML or MIR JSON, image version/target/
/// toolchain mismatch, or device/provenance/section admission failures. Named issue and detail
/// arguments identify the failure where supplied by the mapping; no partial image is returned.
pub fn load_fmir_text_image(
    text: &str,
    path: &Path,
    toolchain_version: &str,
) -> Result<FmirPackageImage, Vec<Diagnostic>> {
    load_fmir_image_with(
        path,
        FmirPackageImageFormat::FmirText,
        &FmirImageErrorStyle {
            label: "fmir-text",
            parse_verb: "parse",
            parse_issue: Some("fmir_text_image_parse_failed"),
            version_issue: "fmir_text_image_version_unsupported",
        },
        || decode_text_image(text, toolchain_version).map(FmirImagePayload::from),
    )
}

/// Decode supplied binary FMIR bytes into an owned, not-yet-execution-validated package image.
///
/// `bytes` uses the postcard wire schema with MIR stored directly, not JSON. The codec checks a
/// readable version prefix before structural decode, then checks the full image's version,
/// target, expected `toolchain_version`, optional device sections, and function provenance.
/// `path` only attributes diagnostics and labels the returned image; no file or source hash is
/// read or recomputed.
///
/// As with `load_fmir_text_image`, successful decoding preserves wire IDs and execution
/// declarations but supplies empty validation metadata. Runtime-requirement, type reconstruction,
/// CLI binding, explicit-entry, and semantic MIR checks remain the consumer's responsibility.
/// Interner strings must still be byte-distinct and all program handles must address the matching
/// arenas; structural deserialization and provenance admission do not establish those facts.
///
/// # Errors
/// Returns path-attributed diagnostics for malformed postcard data, image version/target/toolchain
/// mismatch, or device/provenance/section admission failure. A stale readable version prefix
/// reports the version mismatch even if its older schema would fail structural decoding. No
/// partial image is returned; parse failures carry `detail` without the text loader's named issue.
pub fn load_fmir_image(
    bytes: &[u8],
    path: &Path,
    toolchain_version: &str,
) -> Result<FmirPackageImage, Vec<Diagnostic>> {
    load_fmir_image_with(
        path,
        FmirPackageImageFormat::Fmir,
        &FmirImageErrorStyle {
            label: "fmir",
            parse_verb: "decode",
            parse_issue: None,
            version_issue: "fmir_image_version_unsupported",
        },
        || decode_binary_image(bytes, toolchain_version).map(FmirImagePayload::from),
    )
}

#[cfg(test)]
#[path = "image_test.rs"]
mod tests;
