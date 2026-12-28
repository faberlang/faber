//! Package MIR artifact construction and public check/bind routes.
//!
//! Source routes prepare validated MIR in memory. Source inputs use an absolute
//! entry, directory, or manifest path. Scena artifacts retain source metadata.
//! The bound-program callback leaves execution and admission to its consumer.

use super::{
    Config, Diagnostic, Host, MirSeams, PACKAGE_MIR_MANIFEST_FILE, PackageMirArtifact, Path,
    mir_diag, package_artifact_dir, package_artifact_root, package_mir_manifest,
    with_prepared_package_mir, write_package_image,
};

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
        let mut types = super::TypeTable::from_snapshot(type_snapshot).map_err(|error| {
            vec![mir_diag(
                &prepared.entry_path,
                format!("could not load type metadata: {error}"),
            )]
        })?;
        // This in-memory binding clone uses the same type and symbol identities as the source.
        // Portable snapshots intentionally do not contain checked space metadata.
        types.copy_space_metadata_from(&lowered.validated.validation().types);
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

/// Prepare a package directly for in-process host CLIF-JIT execution without
/// cloning or re-validating the lowered MIR program or snapshotting its type table.
///
/// Lends the already-validated [`super::LoweredMirUnit`] and [`super::PreparedPackageMir`]
/// (including non-error analysis diagnostics, CLI exit status, and phase timings) directly
/// to `run`.
///
/// # Errors
/// Returns analysis, CLI-planning, linking, lowering, validation, or callback diagnostics.
pub fn with_prepared_host_package_mir_with_timing<R, H: Host + ?Sized>(
    config: &Config,
    input: &Path,
    host: &mut H,
    seams: &MirSeams,
    run: impl for<'a> FnOnce(
        &super::PreparedPackageMir<'a>,
        &super::LoweredMirUnit<'a>,
        &mut H,
    ) -> Result<R, Vec<Diagnostic>>,
) -> Result<R, Vec<Diagnostic>> {
    let argumenta = host_argumenta(input, host)?;
    with_prepared_package_mir(config, input, &argumenta, seams, |prepared, lowered| {
        run(prepared, lowered, host)
    })
}

/// Prepare a source package and write its scena metadata under `target/faber-mir/image.toml`.
///
/// Uses immediate CLI planning with `argumenta`. Creates the artifact directory and replaces any
/// previous manifest. The returned artifact stores the prepared entry privately, not the lowered
/// MIR or supplied arguments.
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
