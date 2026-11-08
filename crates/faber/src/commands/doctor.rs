//! Report library-home provenance and structural provider availability for `faber doctor`.
//!
//! Home selection and provider identity/root rules belong to `faber_cli::library`; this module
//! joins those independent facts into an owned snapshot and renders `key=value` lines. It always
//! includes known providers, adding valid provider-named directories with a recognized manifest
//! under the selected home. The display working directory is context, not a lookup base for an
//! explicitly supplied home. Rows are deduplicated and sorted by provider name.
//!
//! Availability checks manifest presence, not contents. A root can be present for a known provider
//! marked `not-found` (a `src` fallback), or absent for an available provider whose Faber manifest
//! fails discovery. Provider compilability and binding validity are not verified. Inspection does
//! not repair providers, alter environment variables, parse `cista.toml`, or launch tools.
//!
//! Ambient home resolution may materialize the embedded runtime cache; a Faber provider's source
//! root is obtained through package discovery. Directory-entry errors and discovery failures are
//! tolerated as missing rows/roots rather than diagnostics. The CLI prints the snapshot even when
//! libraries are absent and does not choose a failure exit status for their absence. Command
//! dispatch installs explicit library-home policy before `cmd_doctor`; resolver policy itself
//! remains in `faber_cli::library`.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use faber_cli::library::{
    KNOWN_LIBRARIES, LibraryAvailability, LibraryHomeSource, LibraryRootRule, library_availability,
    library_root_rule, resolved_library_home, specifier_identity,
};

/// One provider snapshot: identity, structural availability, and root are independent facts.
///
/// Constructed by `doctor_report_for`; presence of one field does not certify another. The row
/// contains no diagnostic or compiler result.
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

/// Owned snapshot of one library home and its provider rows.
///
/// Home/provenance are paired by `doctor_report`; the explicit constructor preserves its arguments.
/// Libraries are ordered lexicographically by provider name, including known missing providers.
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
}

/// Resolve ambient home policy, then inspect providers without treating absence as an error.
///
/// Reads the current directory and process-wide configured library home, falling back to embedded
/// libraries only when no home is configured. A missing configured directory still wins over that
/// fallback. Materialization can write its runtime cache; this function does not install the home
/// into the configured setting or modify provider files.
pub(crate) fn doctor_report() -> DoctorReport {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    match resolved_library_home() {
        Some(home) => doctor_report_for(cwd, Some(home.path), Some(home.source)),
        None => doctor_report_for(cwd, None, None),
    }
}

/// Inspect an explicit home while preserving the supplied display directory and provenance.
///
/// `None` home produces known-provider rows marked not found. The caller should pair an existing
/// home with its provenance; this helper does not enforce that relationship. Unreadable directory
/// entries, non-UTF-8 names, invalid provider segments, and unknown unrecognized checkouts are
/// skipped. Known names remain even when absent. Directory symlinks are followed by metadata
/// queries; paths are neither canonicalized nor checked for containment. A relative home is used
/// as supplied against the process working directory, not joined to `cwd`. No error or diagnostic
/// is returned, and inspection never writes provider files.
pub(crate) fn doctor_report_for(
    cwd: PathBuf,
    library_home: Option<PathBuf>,
    library_home_source: Option<LibraryHomeSource>,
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

    let libraries = names
        .into_iter()
        .map(|name| library_row(library_home.as_deref(), &name))
        .collect();

    DoctorReport {
        cwd,
        library_home,
        library_home_source,
        libraries,
    }
}

/// Keep identity, availability, and root selection independent: none implies the other succeeded.
/// `name` comes from the known inventory or a validated directory segment, not a full specifier.
fn library_row(library_home: Option<&Path>, name: &str) -> DoctorLibraryRow {
    let identity = specifier_identity(name).as_key();
    let provider_repo = library_home.map(|home| home.join(name));
    let availability = provider_repo
        .as_deref()
        .map(library_availability)
        .unwrap_or(LibraryAvailability::NotFound);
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
/// Missing row roots omit the entire root key. The renderer trusts row order and contents, so a
/// manually constructed snapshot is not sorted or deduplicated here. Values are not escaped;
/// embedded newlines in a path can therefore create additional output lines. Performs no I/O or
/// path rechecks.
pub(crate) fn render_doctor_report(report: &DoctorReport) -> String {
    let mut out = String::new();
    writeln!(out, "cwd={}", report.cwd.display()).unwrap();
    match report.library_home.as_ref() {
        Some(path) => writeln!(out, "library_home={}", path.display()).unwrap(),
        None => out.push_str("library_home=\n"),
    }
    let source = report
        .library_home_source
        .map(LibraryHomeSource::as_key)
        .unwrap_or("unset");
    writeln!(out, "library_home_source={source}").unwrap();
    for row in &report.libraries {
        writeln!(
            out,
            "library.{}.availability={}",
            row.name, row.availability
        )
        .unwrap();
        writeln!(out, "library.{}.identity={}", row.name, row.identity).unwrap();
        if let Some(root) = row.root.as_ref() {
            writeln!(out, "library.{}.root={}", row.name, root.display()).unwrap();
        }
    }
    out
}

/// Print the ambient snapshot to stdout; missing libraries are information, not command failure.
pub(super) fn cmd_doctor() {
    let report = doctor_report();
    print!("{}", render_doctor_report(&report));
}
