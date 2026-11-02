//! Bridge prepared package MIR to in-memory images, FMIR wire images, and interpreter execution.
//!
//! `driver` supplies a matched `PreparedPackageMir`/`LoweredMirUnit` pair after package linking
//! and validation. Construction snapshots the merged type table and interner without renumbering
//! their IDs. Source-built images also carry selected validation side tables in memory; text and
//! binary wire images do not serialize that metadata. `radix-mir-fmir` owns schemas, codecs,
//! version/target/toolchain checks, and device-section admission, not package preparation.
//!
//! Loading consumes supplied text or bytes and returns an owned `FmirPackageImage`, not a
//! validation token. Running rebuilds the arenas, binds runtime CLI operands, installs carried
//! metadata, and validates the patched program before interpreting it. Decode success alone does
//! not establish type-table integrity, supported runtime requirements, or executable MIR.
//!
//! Source identity construction reads package files; encoders return strings/bytes without
//! writing them, and loaders use paths only for diagnostics. Execution uses the supplied `Host`
//! and kernel policy, so it can perform host effects or request nonreturning exit/abort. Failures
//! become file-attributed diagnostics; host panics and termination are not caught. `routes` owns
//! image file I/O and host/device route selection, including device execution outside this runner.

use super::{
    DefId, Diagnostic, FMIR_TARGET_NAME, FMIR_TEXT_TARGET_NAME, FmirBinaryImageFile,
    FmirDeviceSection, FmirImageError, FmirPackageImage, FmirPackageImageFormat,
    FmirTextCliSection, FmirTextImageFile, FmirTextProgramSection, FmirTextRuntimeSection,
    FmirTextSourcesSection, FmirTextToolchainSection, FmirTextTypesSection, HashMap, HashSet, Host,
    LoweredMirUnit, MirClosureEnvironment, MirProgram, MirSeams, MirType,
    PACKAGE_MIR_ARTIFACT_VERSION, PackageRunStats, Path, PathBuf, PreparedPackageMir,
    RunnerKernelPolicy, Symbol, TypeTable, TypeTableSnapshot, bind_fmir_text_runtime_cli,
    check_fmir_runtime_requirements, decode_binary_image, decode_text_image, encode_binary_image,
    encode_text_image, fnv64_hex, fs, mir_diag, mir_issue_diag, relative_or_display,
    run_entry_with_process_exit, run_entry_with_stats_and_kernel_policy, runner_diagnostics,
    source_identity,
};

/// Owned side tables needed to revalidate and interpret a source-built package image.
///
/// Definition, function, environment, type, and symbol IDs use the merged program's identity
/// spaces; this carrier performs no remapping or consistency checks. Keep it with the matching
/// program, type snapshot, and ordered interner strings. Fields absent from this carrier remain
/// at a fresh `MirValidationContext`'s defaults when it is applied; it is not a complete context
/// snapshot or a validation proof.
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
    pub struct_field_order: HashMap<DefId, Vec<Symbol>>,
    /// Variant definition to payload symbols in declaration order, with common fields first.
    pub variant_field_order: HashMap<DefId, Vec<Symbol>>,
    /// Resolved display names for structs and enum variants; no interner lookup is needed.
    pub display_names: HashMap<DefId, String>,
    /// Deduplicated locale display tokens and merged function attribution; missing attribution
    /// leaves the runner's default display vocabulary in effect.
    pub display_tokens: radix_mir::MirDisplayTokens,
    /// Struct definition to generic parameter symbols in binding order for field substitution.
    pub struct_type_params: HashMap<DefId, Vec<Symbol>>,
    /// Struct definition to declared implemented-contract definitions used by assignability checks.
    /// A missing or empty set carries no contract memberships.
    pub struct_contracts: HashMap<DefId, HashSet<DefId>>,
    /// Enum definition to generic parameter symbols in binding order for payload substitution.
    pub enum_type_params: HashMap<DefId, Vec<Symbol>>,
    /// Fields lowering allows to be omitted (optional or default-initialized declarations);
    /// aggregate validation also accepts an explicit nil for fields in this set.
    pub optional_struct_fields: HashMap<DefId, HashSet<Symbol>>,
    /// Fields declared `sponte`, recorded as nullable independently of default-based omission.
    pub nullable_struct_fields: HashMap<DefId, HashSet<Symbol>>,
    /// Nominal struct definitions flagged as opaque runtime carriers by lowering.
    pub opaque_structs: HashSet<DefId>,
    /// Canonical sermo definition IDs used to revalidate receiver-checked runtime operations.
    /// Missing IDs disable proof of the matching receiver family; storage release is exempt.
    pub sermo_def: Option<DefId>,
    pub meus_def: Option<DefId>,
    pub tuus_def: Option<DefId>,
    /// Per-struct field-name overrides for JSON/wire conversion. Absence selects the interned field
    /// spelling; an explicitly empty string is still an override.
    pub json_struct_field_keys: HashMap<DefId, HashMap<Symbol, String>>,
    /// Variant definition to its parent enum definition; required for enum aggregate validation.
    pub variant_parents: HashMap<DefId, DefId>,
    /// Enum definition to variants in declaration/tag order; an empty list carries no variants.
    pub enum_variants: HashMap<DefId, Vec<DefId>>,
    /// Variant definition to its zero-based position in `enum_variants`; validation-token
    /// construction rebuilds this index from the enum lists before checking the program.
    pub variant_positions: HashMap<DefId, usize>,
    /// Variant definition to payload-field types, keyed by merged-interner field symbols.
    pub variant_fields: HashMap<DefId, HashMap<Symbol, MirType>>,
    /// Closure environment layouts and capture metadata in merged identity spaces. Snapshots sort
    /// by environment ID; application keys by ID, with a later duplicate replacing an earlier one.
    pub closure_environments: Vec<MirClosureEnvironment>,
    /// Exact `@ ad` route string to handler source definition for in-process runner dispatch.
    /// An empty map registers no handlers.
    pub ad_routes: HashMap<String, DefId>,
}

/// Clone the selected validation side tables without changing any merged identities.
/// This does not snapshot function signatures, layouts, external identities, or every context
/// field. Closure environments are sorted by ID to remove hash-map iteration order from that
/// vector; callers must also carry the matching type/interner snapshot and program.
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
/// diagnostics; this function does not encode bytes. The product seam supplies an optional device
/// section. Only a present device section triggers source-file reads here, in `source_paths` order;
/// a reconstructed package with no device section need not have files at its recorded paths.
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

/// Rebuild and validate an owned image, then run its explicit entry with the supplied host policy.
/// Runtime CLI binding may read `Host::argumenta` and patch the program/interner before validation.
/// The serialized entry name selects CLI patching; the runner independently locates its explicit
/// entry. The device section is not dispatched here; route selection must happen before this call.
///
/// A normal integer entry result requests host exit after truncation to `i32`. Otherwise a
/// successful run applies `image.exit_code` when present; `None` returns normally. No execution
/// limits or dispatcher are installed here. Host exit/abort can terminate or panic, uncaught.
///
/// # Errors
/// Returns unknown-runtime-requirement, type-snapshot, CLI-binding, validation, or runner
/// diagnostics. The first four gates run before the entry, but CLI binding can already query host
/// arguments; runtime diagnostics do not trigger the stored successful-exit fallback.
pub(super) fn run_fmir_package_image<H: Host + ?Sized>(
    mut image: FmirPackageImage,
    host: &mut H,
    kernel_policy: RunnerKernelPolicy,
) -> Result<(), Vec<Diagnostic>> {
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

/// Run an image with diagnostic statistics, preserving the distinction between setup and runtime.
/// Uses the reconstruction, CLI binding, validation, host-effect, and kernel-policy contracts of
/// `run_fmir_package_image`. Once the runner starts, `PackageRunStats::result` retains runtime
/// diagnostics beside the summary instead of returning them as the outer error.
///
/// On a successful run an integer return requests host exit, truncated to `i32`; other return
/// values use the stored exit code if present. Failed runs do neither. Host nonreturning calls
/// and panics still propagate, so not every started execution returns statistics to its caller.
///
/// # Errors
/// Returns requirement, type, CLI, validation, or runner-setup diagnostics without a summary.
/// Recorded runtime failures instead inhabit the returned statistics carrier.
pub(super) fn run_fmir_package_image_with_stats<H: Host + ?Sized>(
    mut image: FmirPackageImage,
    host: &mut H,
    kernel_policy: RunnerKernelPolicy,
) -> Result<PackageRunStats, Vec<Diagnostic>> {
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
        if let Some(radix_mir_runner::Value::Int(code)) = outcome.return_value {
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
/// this helper does not prove that such an image can execute.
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
    device_function_metadata: Vec<radix_mir_fmir::FmirDeviceFunctionMetadata>,
    version: u32,
    /// Canonical text/binary format tag, checked by the corresponding decoder.
    target: String,
    /// Stored relocation root (`.`), not the absolute root used to read source files.
    package_root: String,
    /// Entry source path relative to the package root where possible, for artifact provenance.
    entry: String,
    /// Serialized CLI-patching entry name, currently `run_entry`.
    entry_function: String,
    /// Producer version required to match the expected toolchain when decoding.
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

// Composition borrows provenance alongside generic templates and can remove
// inlined private variants without mutating that history map. Persist exactly
// the metadata belonging to functions in the program being serialized.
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
/// Requires a matched preparation/lowering pair and readable sources under `package_root`.
/// Includes shared header/type/interner/device sections, but not `FmirValidationMetadata`.
/// Returns text to the route for writing; encoding does not revalidate the lowered program.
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
/// Neither conversion supplies the validation side tables absent from the wire schemas.
pub(super) struct FmirImagePayload {
    device_mode: radix_types::DeviceMode,
    device_function_metadata: radix_mir::device::MirDeviceFunctionMetadataMap,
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
    /// Text-image program still requiring JSON decoding into `MirProgram`; `json` holds the raw
    /// program JSON extracted from the admitted outer TOML envelope.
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
/// `decode` must check outer version/target/toolchain/device invariants; this helper only maps
/// its errors, parses a remaining text MIR payload, and supplies empty validation metadata.
/// `path` labels diagnostics and the returned image; it is never opened. `format` and `style`
/// must agree with the decoder, since no cross-check repairs mismatched diagnostic labels.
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
    // The text codec admits the outer TOML and device sections, not the embedded MIR JSON.
    // Keep that second decode here so both wire formats converge on the same unvalidated carrier.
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

/// FMIR image decode-error style: the text and binary loaders report
/// identical diagnostics except for the format label in message text and how
/// the parse arm is reported.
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
/// and outer-version issues come from `style`; device/section issues use fixed names shared by
/// both formats. This reports failures already found by the codec, not additional admission.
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
/// identity is read or rehashed. The codec admits outer image and optional device sections,
/// then this loader parses the nested MIR JSON.
///
/// Success preserves wire arena order, CLI/runtime declarations, optional device data, and source
/// hashes, but carries empty in-memory validation metadata. It does not establish supported
/// runtime requirements, reconstructible types, a valid entry, or semantically valid MIR; the
/// execution route must rebuild the context, bind CLI arguments, and validate before running.
///
/// # Errors
/// Returns path-attributed diagnostics for malformed TOML or MIR JSON, image version/target/
/// toolchain mismatch, or device/section admission failures. Named issue and detail arguments
/// identify the failure where supplied by the mapping; no partial image is returned.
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
/// target, expected `toolchain_version`, and optional device sections. `path` only attributes
/// diagnostics and labels the returned image; no file or source hash is read or recomputed.
///
/// As with `load_fmir_text_image`, successful decoding preserves wire IDs and execution
/// declarations but supplies empty validation metadata. Runtime-requirement, type reconstruction,
/// CLI binding, explicit-entry, and semantic MIR checks remain the consumer's responsibility.
///
/// # Errors
/// Returns path-attributed diagnostics for malformed postcard data, image version/target/toolchain
/// mismatch, or device/section admission failure. A stale readable version prefix reports the
/// version mismatch even if its older schema would fail structural decoding. No partial image
/// is returned; parse failures carry `detail` without the text loader's named parse issue.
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
