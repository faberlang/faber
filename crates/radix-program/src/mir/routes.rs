//! Package MIR artifact construction, runner admission, and public run/check routes.
//!
//! Source routes ask `driver` for one coherent prepared/lowered package; FMIR routes ask `image`
//! to decode owned program/type/symbol data, then rebuild and validate the runtime context before
//! execution. Source inputs use the discovery convention of an absolute entry, directory, or
//! manifest path; interpreted preparation resolves its effective target through `MirSeams`.
//! Build routes create directories and overwrite files through `manifest`; scena stores only
//! source metadata and recompiles its saved entry when run. These wrappers launch no target
//! tools themselves; analysis/device-builder callbacks and the caller's `Host` own further effects.
//!
//! Explicit selection overrides stored selection, then missing stored selection means auto.
//! Selection-aware source runs force host-form kernels for reference/CPU; files cannot re-lower.
//! Runner admission permits those two explicit host requests even with a device section, permits
//! auto only without one, and rejects GPU requests without fallback. Device execution needs the
//! product's in-process session and the lowered-unit callback, not these image runner routes.
//! The bound-program callback deliberately leaves execution/admission to its consumer; the
//! reconstructed-FHIR route runs directly with kernels refused instead of selecting an image route.
//!
//! Errors before execution return diagnostics without invoking the entry, though preparation may
//! already have queried host arguments or evaluated compile-time initializers. Runtime failures
//! may follow visible host effects and are not rolled back. Metered routes retain started-run
//! diagnostics beside statistics; build failures can leave directories or earlier output behind.
//! Image-runner calls install neither a step budget nor a deadline or device dispatcher.
//! Host panics or nonreturning exits are not caught by these wrappers. `FmirImageRouteDecision`
//! is inspection metadata, not a validation token or execution promise.

use radix_types::KernelLowering;
use std::borrow::Cow;

#[cfg_attr(not(feature = "interpreter"), allow(unused_imports))]
use super::{
    AnalyzedProgram, BTreeMap, CliPlanningMode, Config, DeviceSelection, Diagnostic,
    FMIR_IMAGE_FILE, FMIR_TEXT_IMAGE_FILE, FmirPackageImage, FmirPackageImageFormat, Host,
    MirSeams, PACKAGE_MIR_MANIFEST_FILE, PackageFmirImage, PackageFmirTextImage,
    PackageMirArtifact, Path, PathBuf, RunnerKernelPolicy, RunnerStats,
    fmir_package_image_from_lowered, fs, load_fmir_image, load_fmir_text_image, mir_diag,
    mir_issue_diag, package_artifact_dir, package_artifact_root, package_fmir_binary_image,
    package_fmir_text_image, package_mir_manifest, validate_package_mir_manifest,
    with_prepared_package_mir, with_prepared_package_mir_from_loaded,
    with_prepared_package_mir_with_cli_mode, write_package_image,
};
#[cfg(feature = "interpreter")]
use super::{run_fmir_package_image, run_fmir_package_image_with_stats};

/// Diagnostic meter output and status for a package run that actually started.
///
/// Compilation, decoding, argument binding, validation, or route rejection uses the enclosing
/// API's `Err` instead, without statistics. A runtime error is retained here so callers do not
/// lose the collected summary when execution fails. A host exit or panic bypasses this return
/// entirely, even when the runner had already collected measurements.
#[derive(Debug)]
pub struct PackageRunStats {
    /// Collected function-level and aggregate runner measurements, including partial failed runs.
    pub stats: RunnerStats,
    /// Started-run success or runtime diagnostics. `Ok(())` is not the process exit status;
    /// successful return/CLI statuses are delivered through the supplied host's `exit` method.
    pub result: Result<(), Vec<Diagnostic>>,
    /// Source-analysis and MIR preparation phase timings.
    pub timing: super::MirPreparationTiming,
}

/// Clone config only for explicit reference/CPU requests, forcing host-form kernel lowering.
/// Other requests preserve the caller's config, including any existing kernel policy.
fn config_for_selection(config: &Config, selection: DeviceSelection) -> Cow<'_, Config> {
    match selection.kernel_lowering() {
        KernelLowering::Device => Cow::Borrowed(config),
        KernelLowering::Host => Cow::Owned(config.clone().with_host_kernels()),
    }
}

/// Read and copy forwarded arguments for concrete CLI planning before package preparation.
/// The owned vector lets preparation use one snapshot without holding a host borrow. An empty
/// host slice remains empty; an unsupported query or other host failure becomes a diagnostic
/// at `input`.
fn host_argumenta<H: Host + ?Sized>(
    input: &Path,
    host: &mut H,
) -> Result<Vec<String>, Vec<Diagnostic>> {
    Ok(host
        .argumenta()
        .map_err(|e| vec![mir_diag(input, e.message)])?
        .to_vec())
}

/// Prepare an interpreted package and lend a runtime-argument-bound validated program to `run`.
///
/// Reads host arguments before preparation, then clones MIR and reconstructs its matching type,
/// symbol, and validation state for binding. The original lowered unit remains available for
/// device metadata; its own program is not the bound clone. Callback lifetimes prevent retaining
/// references to these temporary arenas. No entry is invoked by this helper itself.
///
/// The callback receives the declared constant CLI exit status (`None` when absent) and the host.
/// It owns execution, device admission, and any successful `host.exit(code)` handling. This is the
/// source-backed seam for a product in-process device session, not the loaded-image runner route.
/// It does not invoke the device-section builder or collect source hashes. The config is not
/// changed for a device request here; consumers needing host-form kernels must set it beforehand.
/// Callback/seam/host panics propagate, and no runtime limits are installed for the callback.
///
/// # Errors
/// Returns host-argument, preparation, type reconstruction, CLI-binding, revalidation, or callback
/// diagnostics. The callback is not called when any prior step fails.
pub fn with_interpreted_bound_package_mir<R, H: Host + ?Sized>(
    config: &Config,
    input: &Path,
    host: &mut H,
    seams: &MirSeams,
    run: impl for<'a, 'v> FnOnce(
        &super::LoweredMirUnit<'a>,
        &radix_mir::ValidatedMir<'v>,
        Option<i32>,
        &mut H,
    ) -> Result<R, Vec<Diagnostic>>,
) -> Result<R, Vec<Diagnostic>> {
    with_interpreted_bound_package_mir_with_timing(
        config,
        input,
        host,
        seams,
        |lowered, validated, exit_code, host, _timing| run(lowered, validated, exit_code, host),
    )
}

/// Prepare an interpreted package as [`with_interpreted_bound_package_mir`] and additionally
/// lend source-analysis and MIR-preparation wall timings to the callback.
///
/// Timing is diagnostic data: analysis and MIR preparation are separate non-overlapping windows,
/// and the latter includes qualification, CLI planning, linking, lowering, and validation. The
/// existing helper remains available to callers that do not need phase observations.
pub fn with_interpreted_bound_package_mir_with_timing<R, H: Host + ?Sized>(
    config: &Config,
    input: &Path,
    host: &mut H,
    seams: &MirSeams,
    run: impl for<'a, 'v> FnOnce(
        &super::LoweredMirUnit<'a>,
        &radix_mir::ValidatedMir<'v>,
        Option<i32>,
        &mut H,
        super::MirPreparationTiming,
    ) -> Result<R, Vec<Diagnostic>>,
) -> Result<R, Vec<Diagnostic>> {
    let argumenta = host_argumenta(input, host)?;
    with_prepared_package_mir(config, input, &argumenta, seams, |prepared, lowered| {
        let (type_snapshot, interner_strings) = super::image::snapshot_context(lowered);
        let types = super::TypeTable::from_snapshot(type_snapshot).map_err(|error| {
            vec![mir_diag(
                &prepared.entry_path,
                format!("could not load type metadata: {error}"),
            )]
        })?;
        let mut interner = super::Interner::from_strings(interner_strings);
        let mut program = lowered.validated.program().clone();
        super::cli_bind::bind_fmir_text_runtime_cli(
            &mut program,
            prepared.fmir_text_cli.as_ref(),
            "run_entry",
            &mut interner,
            &*host,
            &prepared.entry_path,
        )?;
        let mut validation = radix_mir::MirValidationContext::new(&types);
        validation.interner = radix_mir::MirInterner::Borrowed(&interner);
        super::image::apply_validation_metadata(
            &mut validation,
            &super::image::snapshot_validation_metadata(lowered.validated.validation()),
        );
        let validated = radix_mir::ValidatedMir::new(program, validation).map_err(|errors| {
            errors
                .into_iter()
                .map(|error| mir_diag(&prepared.entry_path, error.message))
                .collect::<Vec<_>>()
        })?;
        run(
            lowered,
            &validated,
            prepared.cli_exit_code,
            host,
            prepared.timing,
        )
    })
}

#[cfg(feature = "interpreter")]
/// Analyze a source package, assemble an in-memory image, and run it through runner admission.
///
/// Uses host arguments for immediate CLI planning and the image's stored device selection (auto
/// when no device section exists). This is not an in-process GPU session; device-bearing images
/// under non-host selections are rejected. Successful runs can call `host.exit` for an entry
/// return or recorded CLI status; host effects before a runtime failure are not rolled back.
/// No selection-specific lowering override is applied: use `run_package_mir_with_selection` for
/// an explicit reference/CPU host-form request. A successful exit request never returns `Ok(())`.
///
/// # Errors
/// Returns host-argument, analysis/link/lower, image assembly, selection/admission, requirements,
/// CLI-binding, validation, or runner diagnostics. Preparation/admission failures do not run entry.
///
/// # Panics
/// Host panics propagate; in particular, a buffered host panics on exit or abort.
pub fn run_package_mir<H: Host + ?Sized>(
    config: &Config,
    input: &Path,
    seams: &MirSeams,
    host: &mut H,
) -> Result<(), Vec<Diagnostic>> {
    let argumenta = host_argumenta(input, host)?;
    with_prepared_package_mir(config, input, &argumenta, seams, |prepared, lowered| {
        let image = fmir_package_image_from_lowered(
            prepared,
            lowered,
            prepared.entry_path.clone(),
            FmirPackageImageFormat::Source,
            seams,
        )?;
        // Use the same admission path as persisted images. Retaining a source-built image's
        // validation metadata must not bypass its stored device-selection policy.
        run_loaded_fmir_image_route(image, host)
    })
}

#[cfg(feature = "interpreter")]
/// Run a source package with an explicit selection overriding any stored device request.
///
/// Reference/CPU requests force host-form kernel lowering in a cloned config. Other selections
/// preserve config, but runner admission still refuses GPU execution rather than falling back.
/// Reads host arguments, performs immediate CLI planning, and otherwise follows `run_package_mir`.
///
/// # Errors
/// Returns argument-read, preparation, image assembly, admission, binding, validation, or runtime
/// diagnostics. Effects from an entry that already started are not rolled back.
///
/// # Panics
/// Host panics propagate, including a buffered host's exit/abort requests.
pub fn run_package_mir_with_selection<H: Host + ?Sized>(
    config: &Config,
    input: &Path,
    selection: DeviceSelection,
    seams: &MirSeams,
    host: &mut H,
) -> Result<(), Vec<Diagnostic>> {
    let argumenta = host_argumenta(input, host)?;
    let config = config_for_selection(config, selection);
    with_prepared_package_mir(&config, input, &argumenta, seams, |prepared, lowered| {
        let image = fmir_package_image_from_lowered(
            prepared,
            lowered,
            prepared.entry_path.clone(),
            FmirPackageImageFormat::Source,
            seams,
        )?;
        run_loaded_fmir_image_route_with_selection(image, selection, host)
    })
}

#[cfg(feature = "interpreter")]
/// Run a source package with an explicit selection and opt-in diagnostic meter.
///
/// Uses the same selection, host-form lowering, and admission rules as
/// `run_package_mir_with_selection`. A started run returns `PackageRunStats` even on recorded
/// runtime failure; its `result` must be checked independently of the outer result. Host effects
/// and exit handling follow the unmetered route: an integer entry return takes priority over a
/// recorded CLI status, with truncation to `i32`. Neither exits nor host panics return a summary.
///
/// # Errors
/// Returns diagnostics without a summary for failures before the runner starts: argument reads,
/// preparation, image assembly, admission, requirements, runtime binding, validation, or runner
/// setup (such as missing explicit entry).
///
/// # Panics
/// Host panics propagate, including a buffered host's exit/abort requests.
pub fn run_package_mir_with_selection_and_stats<H: Host + ?Sized>(
    config: &Config,
    input: &Path,
    selection: DeviceSelection,
    seams: &MirSeams,
    host: &mut H,
) -> Result<PackageRunStats, Vec<Diagnostic>> {
    let argumenta = host_argumenta(input, host)?;
    let config = config_for_selection(config, selection);
    with_prepared_package_mir(&config, input, &argumenta, seams, |prepared, lowered| {
        let image = fmir_package_image_from_lowered(
            prepared,
            lowered,
            prepared.entry_path.clone(),
            FmirPackageImageFormat::Source,
            seams,
        )?;
        let mut outcome =
            run_loaded_fmir_image_route_with_selection_and_stats(image, selection, host)?;
        outcome.timing = prepared.timing;
        Ok(outcome)
    })
}

#[cfg(feature = "interpreter")]
/// Lower and run an already reconstructed FHIR package using its explicit local-import links.
///
/// `loaded_links` maps each caller path and binding spelling to the linked unit path. Local
/// resolution uses this table rather than source discovery. Reads arguments from `host`, uses
/// immediate CLI planning, and prepares with the supplied device config. Library resolution still
/// uses the supplied package/seams; this is not a blanket no-I/O guarantee.
/// Runs directly with kernels refused, rather than using image selection admission.
///
/// # Errors
/// Returns host-argument, qualification, CLI/link/lower, image assembly, binding, validation, or
/// runtime diagnostics. Does not execute an entry if an earlier step fails.
///
/// # Panics
/// Host panics propagate, including a buffered host's exit/abort requests.
pub fn run_package_mir_from_loaded<H: Host + ?Sized>(
    config: &Config,
    package: AnalyzedProgram,
    loaded_links: &BTreeMap<PathBuf, BTreeMap<String, PathBuf>>,
    seams: &MirSeams,
    host: &mut H,
) -> Result<(), Vec<Diagnostic>> {
    let diagnostic_path = package.spec.entry.clone();
    let argumenta = host_argumenta(&diagnostic_path, host)?;
    with_prepared_package_mir_from_loaded(
        config,
        package,
        loaded_links,
        &argumenta,
        seams,
        |prepared, lowered| {
            let image = fmir_package_image_from_lowered(
                prepared,
                lowered,
                prepared.entry_path.clone(),
                FmirPackageImageFormat::Source,
                seams,
            )?;
            run_fmir_package_image(image, host, RunnerKernelPolicy::Refuse)
        },
    )
}

/// Prepare a source package and write its scena metadata under `target/faber-mir/image.toml`.
///
/// Uses immediate CLI planning with `argumenta`. Creates the artifact directory and replaces any
/// previous manifest. The returned artifact stores the prepared entry privately, not the lowered
/// MIR or supplied arguments; running it recompiles that source with the then-current host argv.
///
/// # Errors
/// Returns analysis/CLI/link/lower/validation, device-config, layout-discovery, directory-creation,
/// or write diagnostics. Filesystem changes are not transactional and no entry is executed.
pub fn build_package_mir_artifact(
    config: &Config,
    input: &Path,
    argumenta: &[String],
    seams: &MirSeams,
) -> Result<PackageMirArtifact, Vec<Diagnostic>> {
    with_prepared_package_mir(config, input, argumenta, seams, |prepared, _| {
        let package_root = package_artifact_root(input)?;
        let artifact_root = package_artifact_dir(&package_root, &prepared.entry_path, "")?;
        let manifest_path = write_package_image(
            &artifact_root,
            &prepared.entry_path,
            PACKAGE_MIR_MANIFEST_FILE,
            package_mir_manifest(prepared, &package_root),
        )?;
        Ok(PackageMirArtifact {
            root: artifact_root,
            manifest_path,
            entry: prepared.entry_path.clone(),
        })
    })
}

/// Prepare a source package and write `target/faber-mir/image.fmir.txt`.
///
/// Uses image-style CLI planning: supported operand values bind at run time rather than being
/// fixed from `argumenta`. Serializes source identities, type/symbol snapshots, and MIR JSON in
/// a TOML envelope, plus any device payload supplied by the seam. Creates the output directory
/// and replaces an existing image. In-memory validation side tables are not fully serialized.
///
/// # Errors
/// Returns preparation/CLI, discovery, source-read, device-payload, encoding, directory, or write
/// diagnostics. Prior filesystem effects are not rolled back; the program is not executed.
pub fn build_package_fmir_text_image(
    config: &Config,
    input: &Path,
    argumenta: &[String],
    seams: &MirSeams,
) -> Result<PackageFmirTextImage, Vec<Diagnostic>> {
    with_prepared_package_mir_with_cli_mode(
        config,
        input,
        argumenta,
        CliPlanningMode::FmirTextRuntime,
        seams,
        |prepared, lowered| {
            let package_root = package_artifact_root(input)?;
            let artifact_root = package_artifact_dir(&package_root, &prepared.entry_path, "")?;
            let image = package_fmir_text_image(prepared, lowered, &package_root, seams)?;
            let image_path = write_package_image(
                &artifact_root,
                &prepared.entry_path,
                FMIR_TEXT_IMAGE_FILE,
                image,
            )?;
            Ok(PackageFmirTextImage { image_path })
        },
    )
}

/// Prepare a source package and write the binary `target/faber-mir/image.fmir`.
///
/// Shares deferred runtime CLI planning and metadata construction with the text builder, but
/// encodes a postcard envelope containing MIR directly. Creates directories and replaces any
/// existing image. The file omits in-memory validation side tables needed by some programs;
/// successful writing does not prove that a later loaded-image run can revalidate them.
///
/// # Errors
/// Returns preparation/CLI, discovery, source-read, device-payload, encoding, directory, or write
/// diagnostics. No entry is executed and failed writes are not rolled back.
pub fn build_package_fmir_image(
    config: &Config,
    input: &Path,
    argumenta: &[String],
    seams: &MirSeams,
) -> Result<PackageFmirImage, Vec<Diagnostic>> {
    with_prepared_package_mir_with_cli_mode(
        config,
        input,
        argumenta,
        CliPlanningMode::FmirTextRuntime,
        seams,
        |prepared, lowered| {
            let package_root = package_artifact_root(input)?;
            let artifact_root = package_artifact_dir(&package_root, &prepared.entry_path, "")?;
            let image = package_fmir_binary_image(prepared, lowered, &package_root, seams)?;
            let image_path =
                write_package_image(&artifact_root, &prepared.entry_path, FMIR_IMAGE_FILE, image)?;
            Ok(PackageFmirImage { image_path })
        },
    )
}

/// Run FMIR-family preparation under deferred-runtime CLI planning, without writing an image.
///
/// Shares the driver gate with text/binary image builds, including qualification, linking,
/// lowering, validation, runtime-requirement collection, and device config projection. Success
/// proves that preparation passed, not that source hashing, payload construction, encoding, I/O,
/// runner admission, or execution will succeed later. Reads/callbacks during preparation remain.
///
/// # Errors
/// Returns preparation diagnostics, including unsupported runtime-CLI shapes. No entry executes.
pub fn check_package_fmir_route(
    config: &Config,
    input: &Path,
    seams: &MirSeams,
) -> Result<(), Vec<Diagnostic>> {
    with_prepared_package_mir_with_cli_mode(
        config,
        input,
        &[],
        CliPlanningMode::FmirTextRuntime,
        seams,
        |_, _| Ok(()),
    )
}

/// Run scena preparation with immediate CLI planning and empty arguments, writing nothing.
///
/// Shares the build route's driver gates, not its filesystem writes or subsequent execution.
/// Required arguments can therefore reject this check; it is not the argv-free `check --lower`
/// planning mode. Preparation may still read source/manifest/library data through its seams.
///
/// # Errors
/// Returns analysis, CLI-planning, linking, lowering, validation, or device-config diagnostics.
pub fn check_package_scena_route(
    config: &Config,
    input: &Path,
    seams: &MirSeams,
) -> Result<(), Vec<Diagnostic>> {
    with_prepared_package_mir(config, input, &[], seams, |_, _| Ok(()))
}

#[cfg(feature = "interpreter")]
/// Write a binary FMIR artifact but execute the matching source-built in-memory image.
///
/// Uses image-style runtime CLI binding, not the caller's current argv during preparation.
/// Unlike a file reload, the in-memory image retains merged aggregate/closure validation facts;
/// this permits programs that cannot yet revalidate from the serialized image's empty side tables.
/// Both in-memory and serialized image assembly invoke the device-section builder. The callback
/// must tolerate repeated construction from the same preparation; this route does not cache the
/// first section or compare the two results.
///
/// `selection` overrides stored selection at runner admission; this function does not adjust
/// lowering config for it. Callers needing host-form kernels must supply the appropriate config.
/// Writes `target/faber-mir/image.fmir` before running, so a runtime/route failure can leave a
/// validly written artifact. GPU execution is still refused by the image runner route.
///
/// # Errors
/// Returns preparation, discovery, source/payload/encoding/write, admission, binding, validation,
/// or runtime diagnostics. Files and host effects are not rolled back on a later failure.
///
/// # Panics
/// Host panics propagate, including a buffered host's exit/abort requests.
pub fn run_package_fmir_built_image<H: Host + ?Sized>(
    config: &Config,
    input: &Path,
    selection: DeviceSelection,
    seams: &MirSeams,
    host: &mut H,
) -> Result<(), Vec<Diagnostic>> {
    with_prepared_package_mir_with_cli_mode(
        config,
        input,
        &[],
        CliPlanningMode::FmirTextRuntime,
        seams,
        |prepared, lowered| {
            let package_root = package_artifact_root(input)?;
            let artifact_root = package_artifact_dir(&package_root, &prepared.entry_path, "")?;
            let image = fmir_package_image_from_lowered(
                prepared,
                lowered,
                prepared.entry_path.clone(),
                FmirPackageImageFormat::Source,
                seams,
            )?;
            let encoded = package_fmir_binary_image(prepared, lowered, &package_root, seams)?;
            write_package_image(
                &artifact_root,
                &prepared.entry_path,
                FMIR_IMAGE_FILE,
                encoded,
            )?;
            run_loaded_fmir_image_route_with_selection(image, selection, host)
        },
    )
}

#[cfg(feature = "interpreter")]
/// Check a scena artifact's manifest markers, then recompile and run its stored source entry.
///
/// Reads `artifact.manifest_path` but does not deserialize its entry/source/requirement records.
/// The private entry retained by the builder selects source; changed source/config/host arguments
/// can therefore change the program that runs. `artifact.root` is not consulted for execution.
///
/// # Errors
/// Returns manifest-read or required-marker diagnostics, then any `run_package_mir` diagnostics.
/// A rejected manifest prevents recompilation/execution; later runtime effects are not rolled back.
///
/// # Panics
/// Host panics propagate, including a buffered host's exit/abort requests.
pub fn run_package_mir_artifact<H: Host + ?Sized>(
    config: &Config,
    artifact: &PackageMirArtifact,
    seams: &MirSeams,
    host: &mut H,
) -> Result<(), Vec<Diagnostic>> {
    let manifest = fs::read_to_string(&artifact.manifest_path).map_err(|error| {
        vec![mir_diag(
            &artifact.manifest_path,
            format!("could not read package MIR artifact manifest: {error}"),
        )]
    })?;
    validate_package_mir_manifest(&manifest, &artifact.manifest_path)?;
    run_package_mir(config, &artifact.entry, seams, host)
}

/// Read and production-decode an FMIR text file against the supplied toolchain version.
/// Read errors are attributed to the image path. Success is still unvalidated MIR and does not
/// check runtime requirements or resolve stored selection; the route performs those gates next.
fn load_fmir_text_image_from_file(
    image: &PackageFmirTextImage,
    seams: &MirSeams,
) -> Result<FmirPackageImage, Vec<Diagnostic>> {
    let image_text = fs::read_to_string(&image.image_path).map_err(|error| {
        vec![mir_diag(
            &image.image_path,
            format!("could not read fmir-text image: {error}"),
        )]
    })?;
    load_fmir_text_image(&image_text, &image.image_path, seams.toolchain_version)
}

#[cfg(feature = "interpreter")]
/// Read, production-decode, and run a text FMIR image using its stored selection.
///
/// Checks against `seams.toolchain_version` and uses host arguments for any deferred CLI schema.
/// No source recompilation occurs. Reconstructs arenas and validation facts before running;
/// decoded images' empty side tables can reject MIR needing aggregate/closure metadata.
/// Device-bearing auto/GPU requests fail runner admission, never silently use host execution.
///
/// # Errors
/// Returns file/decode, stored-selection/admission, requirements, type/CLI/validation, or runtime
/// diagnostics. Host effects already performed by a started entry are not rolled back.
///
/// # Panics
/// Host panics propagate, including a buffered host's exit/abort requests.
pub fn run_package_fmir_text_image<H: Host + ?Sized>(
    image: &PackageFmirTextImage,
    seams: &MirSeams,
    host: &mut H,
) -> Result<(), Vec<Diagnostic>> {
    let loaded = load_fmir_text_image_from_file(image, seams)?;
    run_loaded_fmir_image_route(loaded, host)
}

#[cfg(feature = "interpreter")]
/// Run a text FMIR file with an explicit override instead of its stored device selection.
///
/// Shares decoding, binding, and revalidation with `run_package_fmir_text_image`. Reference/CPU
/// selects runner kernel execution but cannot convert an already lowered image to host form.
/// GPU requests still fail closed. Successful return/CLI statuses go through the supplied host.
///
/// # Errors
/// Returns read/decode, admission, requirements, type/CLI/validation, or runtime diagnostics.
///
/// # Panics
/// Host panics propagate, including a buffered host's exit/abort requests.
pub fn run_package_fmir_text_image_with_selection<H: Host + ?Sized>(
    image: &PackageFmirTextImage,
    selection: DeviceSelection,
    seams: &MirSeams,
    host: &mut H,
) -> Result<(), Vec<Diagnostic>> {
    let loaded = load_fmir_text_image_from_file(image, seams)?;
    run_loaded_fmir_image_route_with_selection(loaded, selection, host)
}

#[cfg(feature = "interpreter")]
/// Run the binary file named by an artifact carrier using its stored selection.
///
/// Delegates to `run_fmir_image_path`; possession of the path carrier bypasses no load, toolchain,
/// runtime-requirement, CLI-binding, or MIR validation check.
///
/// # Errors
/// Returns the binary path route's read/decode, selection/admission, binding/validation, or runtime
/// diagnostics; execution effects are not rolled back on runtime failure.
///
/// # Panics
/// Host panics propagate, including a buffered host's exit/abort requests.
pub fn run_package_fmir_image<H: Host + ?Sized>(
    image: &PackageFmirImage,
    seams: &MirSeams,
    host: &mut H,
) -> Result<(), Vec<Diagnostic>> {
    run_fmir_image_path(&image.image_path, seams, host)
}

#[cfg(feature = "interpreter")]
/// Run a binary artifact with an explicit selection overriding its stored request.
///
/// Delegates to `run_fmir_image_path_with_selection`. The override changes admission/kernel
/// policy, not serialized MIR, and cannot enable GPU execution through this runner-only route.
///
/// # Errors
/// Returns file/decode, admission, requirements, type/CLI/validation, or runtime diagnostics.
///
/// # Panics
/// Host panics propagate, including a buffered host's exit/abort requests.
pub fn run_package_fmir_image_with_selection<H: Host + ?Sized>(
    image: &PackageFmirImage,
    selection: DeviceSelection,
    seams: &MirSeams,
    host: &mut H,
) -> Result<(), Vec<Diagnostic>> {
    run_fmir_image_path_with_selection(&image.image_path, Some(selection), seams, host)
}

#[cfg(feature = "interpreter")]
/// Admit a loaded image to the CPU/FMIR runner route, or fail closed.
///
/// Device execution uses the product's in-process session, which needs a lowered unit that a
/// loaded image does not carry. The former child-process route is not available here:
///
/// - `interpreter` and `cpu` admit the runner and permit kernels, even with a device section;
///   this does not re-lower MIR or guarantee that every intrinsic is runner-supported;
/// - a device-bearing image under any other selection fails with
///   `E_DEVICE_IMAGE_ROUTE_RETIRED`;
/// - an explicit GPU selection with no device section fails closed.
fn admit_runner_route(
    image: &FmirPackageImage,
    selection: DeviceSelection,
) -> Result<(), Vec<Diagnostic>> {
    if matches!(
        selection,
        DeviceSelection::Cpu | DeviceSelection::Interpreter
    ) {
        return Ok(());
    }
    if image.device.is_some() {
        return Err(vec![mir_issue_diag(
            &image.diagnostic_path,
            "E_DEVICE_IMAGE_ROUTE_RETIRED",
            "this FMIR image carries a device section, and the child-process device route that ran such images is retired; device execution is the in-process device session, which needs the package source (`faber run <package>`), not a packaged image. Pass `--device cpu` to run the image's kernels on the host-form runner",
        )]);
    }
    if selection != DeviceSelection::Auto {
        return Err(vec![mir_diag(
            &image.diagnostic_path,
            format!(
                "explicit device selection `{}` cannot run on the CPU/FMIR runner route; device execution runs through the in-process device session (`faber run` of a package built with `device-runtime`), and CPU-only images never silently fall back",
                selection.spelling()
            ),
        )
        .with_arg("selection", selection.spelling())]);
    }
    Ok(())
}

#[cfg(feature = "interpreter")]
/// Resolve stored selection, then apply the explicit-selection runner admission path.
///
/// No device section defaults to auto; unsupported stored selections return diagnostics before
/// execution. Explicit reference/CPU overrides use the sibling helper instead of this resolver.
pub(super) fn run_loaded_fmir_image_route<H: Host + ?Sized>(
    image: FmirPackageImage,
    host: &mut H,
) -> Result<(), Vec<Diagnostic>> {
    let selection = image.route_selection()?;
    run_loaded_fmir_image_route_with_selection(image, selection, host)
}

#[cfg(feature = "interpreter")]
/// Admit runner execution with an overriding request, then apply its kernel policy.
///
/// Reference/CPU may run even with a device section; other device-bearing requests and GPU
/// requests without a section return diagnostics. Remaining checks and host effects occur in
/// `image::run_fmir_package_image`; no fallback or re-lowering happens here.
pub(super) fn run_loaded_fmir_image_route_with_selection<H: Host + ?Sized>(
    image: FmirPackageImage,
    selection: DeviceSelection,
    host: &mut H,
) -> Result<(), Vec<Diagnostic>> {
    admit_runner_route(&image, selection)?;
    run_fmir_package_image(image, host, selection.kernel_policy())
}

#[cfg(feature = "interpreter")]
/// Apply the same admission policy as the unmetered route, then arm runner statistics.
///
/// Admission and pre-entry failures use the outer diagnostic result; started-run failures are
/// retained inside `PackageRunStats`. Metering never relaxes selection or kernel policy.
pub(super) fn run_loaded_fmir_image_route_with_selection_and_stats<H: Host + ?Sized>(
    image: FmirPackageImage,
    selection: DeviceSelection,
    host: &mut H,
) -> Result<PackageRunStats, Vec<Diagnostic>> {
    admit_runner_route(&image, selection)?;
    run_fmir_package_image_with_stats(image, host, selection.kernel_policy())
}

#[cfg(feature = "interpreter")]
/// Read and run a binary FMIR file with no selection override.
///
/// Uses the stored device selection, defaulting to auto when no device section exists; unknown
/// stored requests fail closed. Otherwise follows `run_fmir_image_path_with_selection`, including
/// runtime CLI binding and successful status reporting through `host`.
///
/// # Errors
/// Returns read/decode, stored-selection/admission, requirements, type/CLI/validation, or runtime
/// diagnostics. A started program's earlier host effects are not rolled back.
///
/// # Panics
/// Host panics propagate, including a buffered host's exit/abort requests.
pub fn run_fmir_image_path<H: Host + ?Sized>(
    image_path: &Path,
    seams: &MirSeams,
    host: &mut H,
) -> Result<(), Vec<Diagnostic>> {
    run_fmir_image_path_with_selection(image_path, None, seams, host)
}

/// Read and production-decode a binary FMIR file against the supplied toolchain version.
/// Read errors use the supplied path. Success establishes codec admission, not type-arena
/// reconstruction, declared-runtime compatibility, semantic MIR validity, or runner support.
fn load_fmir_image_from_path(
    image_path: &Path,
    seams: &MirSeams,
) -> Result<FmirPackageImage, Vec<Diagnostic>> {
    let image_bytes = fs::read(image_path).map_err(|error| {
        vec![mir_diag(
            image_path,
            format!("could not read fmir image: {error}"),
        )]
    })?;
    load_fmir_image(&image_bytes, image_path, seams.toolchain_version)
}

#[cfg(feature = "interpreter")]
/// Production-decode a binary FMIR file, admit its runner route, bind arguments, and execute.
///
/// `Some(selection)` overrides the stored request, including an otherwise unsupported stored
/// selection; `None` resolves the stored request or defaults to auto without a device section.
/// Reference/CPU permits runner kernels but does not re-lower serialized MIR. GPU execution
/// belongs to a source-backed device session and is refused here rather than falling back.
///
/// Reads the file and host argv as needed, rebuilds type/symbol arenas, and revalidates MIR.
/// Successful entry-return/CLI statuses are reported through `host.exit`; runtime effects are
/// not transactional. Decoded aggregate/closure side tables currently remain empty.
///
/// # Errors
/// Returns read/decode/toolchain, selection/admission, requirements, type reconstruction,
/// CLI-binding, validation, or runner diagnostics. No entry starts after an admission failure.
///
/// # Panics
/// Host panics propagate, including a buffered host's exit/abort requests.
pub fn run_fmir_image_path_with_selection<H: Host + ?Sized>(
    image_path: &Path,
    selection_override: Option<DeviceSelection>,
    seams: &MirSeams,
    host: &mut H,
) -> Result<(), Vec<Diagnostic>> {
    let loaded = load_fmir_image_from_path(image_path, seams)?;
    let selection = match selection_override {
        Some(selection) => selection,
        None => loaded.route_selection()?,
    };
    run_loaded_fmir_image_route_with_selection(loaded, selection, host)
}

/// Device declarations extracted from a decoded binary image, not a runnable-route guarantee.
///
/// Production envelope/device integrity has been checked by the loader, but program validation
/// and runner admission have not occurred. An empty artifact list does not establish CPU-only
/// execution: `requires_device` records section presence independently.
pub struct FmirImageRouteDecision {
    /// Whether a device section is present, even if it declares no backend artifacts.
    pub requires_device: bool,
    /// Stored selection, or auto when no device section exists. Unknown/unsupported requests
    /// cannot be returned because selection resolution rejects them before constructing this value.
    pub declared_selection: DeviceSelection,
    /// Cloned backend artifact declarations with canonical bytes and content digests checked by
    /// device-section decoding. Empty if there is no section or no artifacts; availability on
    /// the current host is not established by their presence.
    pub declared_artifacts: Vec<radix_mir_fmir::FmirDeviceArtifact>,
}

/// Decode a binary image and inspect its declared device selection/artifacts without executing.
///
/// Reads the file and applies production envelope/device-integrity and toolchain checks. Resolves
/// the stored selection but does not call runner admission, check declared runtime requirements,
/// bind CLI arguments, reconstruct the type arena, or validate MIR. A successful decision can
/// therefore describe an image that no runner route will execute. A later run loads it again;
/// inspection is not a token pinning the file contents against subsequent changes.
///
/// # Errors
/// Returns read/decode/toolchain/device-integrity or unsupported stored-selection diagnostics.
pub fn fmir_image_route_decision(
    image_path: &Path,
    seams: &MirSeams,
) -> Result<FmirImageRouteDecision, Vec<Diagnostic>> {
    let loaded = load_fmir_image_from_path(image_path, seams)?;
    let requires_device = loaded.device.is_some();
    let declared_selection = loaded.route_selection()?;
    let declared_artifacts = loaded
        .device
        .as_ref()
        .map(|device| device.artifacts.artifact.clone())
        .unwrap_or_default();
    Ok(FmirImageRouteDecision {
        requires_device,
        declared_selection,
        declared_artifacts,
    })
}
