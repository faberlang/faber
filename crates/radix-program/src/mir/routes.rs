//! Package MIR artifact construction, runner admission, and public run/check routes.
//!
//! Source and reconstructed-FHIR routes prepare validated MIR in memory. Source inputs use an
//! absolute entry, directory, or manifest path. Scena artifacts retain source metadata and
//! recompile their entry. Device payloads come from the caller's seam; runner admission permits
//! explicit host requests with a device section and rejects GPU requests without fallback.
//! The bound-program callback leaves execution and admission to its consumer.
//!
//! Errors before execution return diagnostics without invoking the entry, though preparation may
//! already have queried host arguments or evaluated compile-time initializers. Runtime failures
//! may follow visible host effects and are not rolled back. Metered routes retain started-run
//! diagnostics beside statistics; build failures can leave directories or earlier output behind.
//! Image-runner calls install neither a step budget nor a deadline or device dispatcher.
//! Host panics or nonreturning exits are not caught by these wrappers.

use radix_types::KernelLowering;
use std::borrow::Cow;

#[cfg_attr(not(feature = "interpreter"), allow(unused_imports))]
use super::{
    AnalyzedProgram, BTreeMap, Config, DeviceSelection, Diagnostic, FmirPackageImage,
    FmirPackageImageFormat, Host, MirSeams, PACKAGE_MIR_MANIFEST_FILE, PackageMirArtifact, Path,
    PathBuf, RunnerKernelPolicy, RunnerStats, fmir_package_image_from_lowered, fs, mir_diag,
    mir_issue_diag, package_artifact_dir, package_artifact_root, package_mir_manifest,
    validate_package_mir_manifest, with_prepared_package_mir,
    with_prepared_package_mir_from_loaded, write_package_image,
};
#[cfg(feature = "interpreter")]
use super::{run_fmir_package_image, run_fmir_package_image_with_stats};

/// Diagnostic meter output and status for a package run that actually started.
///
/// Compilation, argument planning, validation, or route rejection uses the enclosing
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
/// symbol, and validation state. The original lowered unit remains available for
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
/// Returns host-argument, preparation, type reconstruction, revalidation, or callback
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
        let interner = super::Interner::from_strings(interner_strings);
        let program = lowered.validated.program().clone();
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
/// CLI planning, validation, or runner diagnostics. Preparation/admission failures do not run entry.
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
        // Retained validation metadata must not bypass the stored device-selection policy.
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
/// Returns argument-read, preparation, image assembly, admission, validation, or runtime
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
/// preparation, image assembly, admission, requirements, validation, or runner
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
/// Returns host-argument, qualification, CLI/link/lower, image assembly, validation, or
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
        super::driver::CarriedCli::Parsed(&argumenta),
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
