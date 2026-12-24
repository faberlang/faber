//! Report library-home provenance, provider availability, and installed plugins for `faber doctor`.
//!
//! Home selection and provider identity/root rules belong to `faber_cli::library`; plugin search
//! precedence belongs to [`super::device_plugin`]. This module joins those independent facts into
//! an owned snapshot, renders pure `key=value` lines for stdout, and renders actionable warnings
//! for stderr when common libraries, emitters, or runtime plugins are missing.
//!
//! Availability checks manifest or executable presence, not contents. A root can be present for a
//! known provider marked `not-found` (a `src` fallback), or absent for an available provider whose
//! Faber manifest fails discovery. Provider compilability, plugin capability handshakes, and
//! binding validity are not verified here. Inspection does not repair providers, alter environment
//! variables, parse `cista.toml`, or launch tools.
//!
//! Ambient home resolution may materialize the embedded runtime cache; a Faber provider's source
//! root is obtained through package discovery. Directory-entry errors and discovery failures are
//! tolerated as missing rows/roots rather than diagnostics. The CLI prints the snapshot even when
//! libraries or plugins are absent and does not choose a failure exit status for their absence.
//! Command dispatch installs explicit library-home policy before `cmd_doctor`; resolver policy
//! itself remains in `faber_cli::library`.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use faber_cli::library::{
    KNOWN_LIBRARIES, LibraryAvailability, LibraryHomeSource, LibraryRootRule, library_availability,
    library_root_rule, resolved_library_home, specifier_identity,
};

use super::device_plugin;

/// One provider snapshot: identity, structural availability, and root are independent facts.
///
/// Constructed by `doctor_report_for` / `doctor_report_for_with_plugins`; presence of one field
/// does not certify another. The row contains no diagnostic or compiler result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DoctorLibraryRow {
    /// Provider segment used as the `library.<name>` key component.
    pub name: String,
    /// Case-sensitive specifier identity key: `builtin` for `norma`, otherwise `package`.
    /// This depends on the provider name, not on manifest contents or availability.
    pub identity: &'static str,
    /// Manifest-presence key: `faber-package`, `cista-source-package`, or `not-found`.
    /// This is not a compilation or manifest-validation result.
    pub availability: &'static str,
    /// Selected interface source root, or `None` if no rule applies or discovery fails.
    /// A root may coexist with `not-found` when a known provider has only a `src` directory.
    pub root: Option<PathBuf>,
}

/// One external plugin snapshot for `emitter.<name>` or `device.<name>` rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DoctorPluginRow {
    /// Target or backend stem used as the `emitter.<name>` / `device.<name>` key component.
    pub name: String,
    /// Executable-presence key: `installed` or `not-found`.
    pub availability: &'static str,
    /// Resolved executable path when `availability == "installed"`.
    pub path: Option<PathBuf>,
}

/// Owned snapshot of one library home, its provider rows, discovered plugins, and warnings.
///
/// Home/provenance are paired by `doctor_report`; the explicit constructors preserve their
/// arguments. Libraries, emitters, and device plugin rows are ordered lexicographically by name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DoctorReport {
    /// Display working directory supplied to the explicit constructor; the ambient constructor
    /// queries the current directory and falls back to `.` on failure. It is not a provider root.
    pub cwd: PathBuf,
    /// Selected provider-parent directory, or `None` if neither configured nor embedded home
    /// resolves.
    pub library_home: Option<PathBuf>,
    /// Selection provenance, or `None` when no source was supplied/resolved.
    pub library_home_source: Option<LibraryHomeSource>,
    /// Sorted, name-deduplicated provider snapshots; not restricted to providers used by a package.
    pub libraries: Vec<DoctorLibraryRow>,
    /// Sorted, name-deduplicated emitter plugin snapshots (`faber-emit-*`).
    pub emitters: Vec<DoctorPluginRow>,
    /// Sorted, name-deduplicated device runtime plugin snapshots (`faber-device-*`).
    pub devices: Vec<DoctorPluginRow>,
    /// Concise, actionable warnings rendered to stderr by `cmd_doctor`.
    pub warnings: Vec<String>,
}

/// Common external emitter targets inspected by `faber doctor` on the current host platform.
pub(crate) fn common_emitter_targets() -> &'static [&'static str] {
    #[cfg(target_os = "macos")]
    {
        &["rust", "ts", "python", "go", "c", "wasm", "metal"]
    }
    #[cfg(not(target_os = "macos"))]
    {
        &["rust", "ts", "python", "go", "c", "wasm", "cuda", "amd"]
    }
}

/// Common device runtime plugin names inspected by `faber doctor` on the current host platform.
///
/// The unified `faber-device-runtime` executable serves CPU, Metal, CUDA, and AMD backends;
/// backend-specific legacy names (such as `device.metal`) are only listed if explicitly installed.
pub(crate) fn common_device_plugins() -> &'static [&'static str] {
    &["runtime"]
}

/// Resolve ambient home policy and plugin search directories, then inspect without failing on
/// absent installations.
///
/// Reads the current directory, process-wide configured library home, and standard plugin search
/// locations (development links, running toolchain, `~/.faber/current`, legacy `~/.faber`, and
/// `PATH`). Falling back to embedded libraries can materialize its runtime cache; this function
/// does not install the home into the configured setting or modify provider files.
pub(crate) fn doctor_report() -> DoctorReport {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let emitter_dirs = device_plugin::emitter_plugin_dirs();
    let device_dirs = device_plugin::device_plugin_dirs();
    let mut report = match resolved_library_home() {
        Some(home) => doctor_report_for_with_plugins(
            cwd,
            Some(home.path),
            Some(home.source),
            &emitter_dirs,
            &device_dirs,
        ),
        None => doctor_report_for_with_plugins(cwd, None, None, &emitter_dirs, &device_dirs),
    };
    // A checkout shadows the embedded library even if its manifest is invalid.
    let checkout = report
        .library_home
        .as_ref()
        .is_some_and(|home| home.join("norma").is_dir());
    if !checkout && let Some(row) = report.libraries.iter_mut().find(|row| row.name == "norma") {
        row.availability = "embedded";
        row.root = None;
    }
    report.warnings = collect_doctor_warnings(&report.libraries, &report.emitters, &report.devices);
    report
}

/// Inspect an explicit home with empty plugin search directories so callers stay isolated from the
/// host environment.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn doctor_report_for(
    cwd: PathBuf,
    library_home: Option<PathBuf>,
    library_home_source: Option<LibraryHomeSource>,
) -> DoctorReport {
    doctor_report_for_with_plugins(cwd, library_home, library_home_source, &[], &[])
}

/// Inspect an explicit home and explicit plugin search directories while preserving display
/// context and provenance.
///
/// `None` home produces known-provider rows marked not found. Unreadable directory entries,
/// non-UTF-8 names, invalid provider segments, and unknown unrecognized checkouts are skipped.
/// Known library, common emitter, and common device plugin names remain visible even when absent;
/// extra installed `faber-emit-*` and `faber-device-*` executables are appended in sorted order.
/// Inspection never launches subprocesses or writes provider files.
pub(crate) fn doctor_report_for_with_plugins(
    cwd: PathBuf,
    library_home: Option<PathBuf>,
    library_home_source: Option<LibraryHomeSource>,
    emitter_dirs: &[PathBuf],
    device_dirs: &[PathBuf],
) -> DoctorReport {
    // Keep known names even without manifests so missing installations remain visible. Unknown
    // names require a recognized manifest to avoid treating arbitrary home subdirectories as
    // providers; a bare src directory is enough for a root rule but not for this inventory.
    let mut names = BTreeSet::new();
    for name in KNOWN_LIBRARIES {
        names.insert((*name).to_owned());
    }
    if let Some(home) = library_home.as_ref()
        && let Ok(entries) = std::fs::read_dir(home)
    {
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
                continue;
            };
            if radix::program::library::is_valid_provider_segment(name)
                && library_availability(&path) != LibraryAvailability::NotFound
            {
                names.insert(name.to_owned());
            }
        }
    }

    let libraries: Vec<DoctorLibraryRow> = names
        .into_iter()
        .map(|name| library_row(library_home.as_deref(), &name))
        .collect();
    let emitters = emitter_rows(emitter_dirs);
    let devices = device_rows(device_dirs);
    let warnings = collect_doctor_warnings(&libraries, &emitters, &devices);

    DoctorReport {
        cwd,
        library_home,
        library_home_source,
        libraries,
        emitters,
        devices,
        warnings,
    }
}

/// Build sorted emitter plugin availability rows for common targets plus any installed extras.
fn emitter_rows(emitter_dirs: &[PathBuf]) -> Vec<DoctorPluginRow> {
    let mut names = BTreeSet::new();
    for name in common_emitter_targets() {
        names.insert((*name).to_owned());
    }
    for (name, _) in device_plugin::discover_emitter_plugins_in(emitter_dirs) {
        names.insert(name);
    }
    names
        .into_iter()
        .map(|name| {
            let path = device_plugin::find_emitter_plugin_in(emitter_dirs, &name);
            DoctorPluginRow {
                name,
                availability: if path.is_some() {
                    "installed"
                } else {
                    "not-found"
                },
                path,
            }
        })
        .collect()
}

/// Build sorted device runtime availability rows for common backends plus any installed extras.
fn device_rows(device_dirs: &[PathBuf]) -> Vec<DoctorPluginRow> {
    let mut names = BTreeSet::new();
    for name in common_device_plugins() {
        names.insert((*name).to_owned());
    }
    for (name, _) in device_plugin::discover_device_plugins_in(device_dirs) {
        names.insert(name);
    }
    names
        .into_iter()
        .map(|name| {
            let path = device_plugin::find_exact_device_plugin_in(device_dirs, &name);
            let availability = if path.is_some() {
                "installed"
            } else if cfg!(feature = "device-runtime")
                && common_device_plugins().contains(&name.as_str())
            {
                "built-in"
            } else {
                "not-found"
            };
            DoctorPluginRow {
                name,
                availability,
                path,
            }
        })
        .collect()
}

/// Summarize absent known libraries, missing common emitters, and absent device runtime plugins.
fn collect_doctor_warnings(
    libraries: &[DoctorLibraryRow],
    emitters: &[DoctorPluginRow],
    devices: &[DoctorPluginRow],
) -> Vec<String> {
    let mut warnings = Vec::new();

    let missing_libraries: Vec<&str> = libraries
        .iter()
        .filter(|row| {
            KNOWN_LIBRARIES.contains(&row.name.as_str()) && row.availability == "not-found"
        })
        .map(|row| row.name.as_str())
        .collect();
    if !missing_libraries.is_empty() {
        warnings.push(format!(
            "missing libraries: {}; install with `faber library install @faberlang/<name>`",
            missing_libraries.join(", ")
        ));
    }

    let common_emitters: BTreeSet<&str> = common_emitter_targets().iter().copied().collect();
    let any_emitter_installed = emitters.iter().any(|row| row.availability == "installed");
    let missing_common_emitters: Vec<&str> = emitters
        .iter()
        .filter(|row| {
            common_emitters.contains(row.name.as_str()) && row.availability == "not-found"
        })
        .map(|row| row.name.as_str())
        .collect();
    if !any_emitter_installed {
        warnings.push(format!(
            "no emitter plugins installed (missing: {}); install with `faber library install @faberlang/faber-emit-<target>`",
            missing_common_emitters.join(", ")
        ));
    } else if !missing_common_emitters.is_empty() {
        warnings.push(format!(
            "missing emitter plugins: {}; install with `faber library install @faberlang/faber-emit-<target>`",
            missing_common_emitters.join(", ")
        ));
    }

    let any_device_available = devices
        .iter()
        .any(|row| matches!(row.availability, "installed" | "built-in"));
    if !any_device_available {
        warnings.push(
            "no device runtime plugin installed (`faber-device-runtime` in active toolchain, ~/.faber/devices, or PATH); install with `faber library install @faberlang/faber-device-runtime`"
                .to_owned(),
        );
    }

    warnings
}

/// Keep identity, availability, and root selection independent: none implies the other succeeded.
/// `name` comes from the known inventory or a validated directory segment, not a full specifier.
fn library_row(library_home: Option<&Path>, name: &str) -> DoctorLibraryRow {
    let identity = specifier_identity(name).as_key();
    let provider_repo = library_home.map(|home| home.join(name));
    let availability = provider_repo
        .as_deref()
        .map_or(LibraryAvailability::NotFound, library_availability);
    let root =
        provider_repo
            .as_deref()
            .and_then(|provider_repo| match library_root_rule(provider_repo) {
                Some(LibraryRootRule::FaberToml) => {
                    interface_root_for_faber_checkout(provider_repo)
                }
                Some(LibraryRootRule::SrcFallback) => Some(provider_repo.join("src")),
                None => None,
            });
    DoctorLibraryRow {
        name: name.to_owned(),
        identity,
        availability: availability.as_key(),
        root,
    }
}

/// Ask package discovery for the source root; manifest presence alone does not prove validity.
/// The optional root hides discovery diagnostics because doctor reports structure, not a check.
fn interface_root_for_faber_checkout(provider_repo: &Path) -> Option<PathBuf> {
    let spec = faber_cli::package::discover_package(provider_repo).ok()?;
    Some(spec.source_root)
}

/// Render a snapshot in row order as newline-terminated, unescaped `key=value` lines.
///
/// An absent home prints an empty `library_home` value; absent provenance prints `unset`.
/// Missing row roots and missing plugin paths omit their corresponding keys. The renderer trusts
/// row order and contents, so a manually constructed snapshot is not sorted or deduplicated here.
/// Performs no I/O or path rechecks.
pub(crate) fn render_doctor_report(report: &DoctorReport) -> String {
    let mut out = String::new();
    out.push_str(&format!("cwd={}\n", report.cwd.display()));
    match report.library_home.as_ref() {
        Some(path) => out.push_str(&format!("library_home={}\n", path.display())),
        None => out.push_str("library_home=\n"),
    }
    let source = report
        .library_home_source
        .map_or("unset", LibraryHomeSource::as_key);
    out.push_str(&format!("library_home_source={source}\n"));
    for row in &report.libraries {
        out.push_str(&format!(
            "library.{}.availability={}\n",
            row.name, row.availability
        ));
        out.push_str(&format!("library.{}.identity={}\n", row.name, row.identity));
        if let Some(root) = row.root.as_ref() {
            out.push_str(&format!("library.{}.root={}\n", row.name, root.display()));
        }
    }
    for row in &report.emitters {
        out.push_str(&format!(
            "emitter.{}.availability={}\n",
            row.name, row.availability
        ));
        if let Some(path) = row.path.as_ref() {
            out.push_str(&format!("emitter.{}.path={}\n", row.name, path.display()));
        }
    }
    for row in &report.devices {
        out.push_str(&format!(
            "device.{}.availability={}\n",
            row.name, row.availability
        ));
        if let Some(path) = row.path.as_ref() {
            out.push_str(&format!("device.{}.path={}\n", row.name, path.display()));
        }
    }
    out
}

/// Render doctor warnings as `warning: <msg>\n` lines for stderr.
pub(crate) fn render_doctor_warnings(report: &DoctorReport) -> String {
    let mut out = String::new();
    for warning in &report.warnings {
        out.push_str(&format!("warning: {warning}\n"));
    }
    out
}

/// Print the ambient snapshot to stdout and any actionable warnings to stderr; missing libraries
/// or plugins are information, not command failure.
pub(super) fn cmd_doctor() {
    let report = doctor_report();
    print!("{}", render_doctor_report(&report));
    let warnings = render_doctor_warnings(&report);
    if !warnings.is_empty() {
        eprint!("{warnings}");
    }
}
