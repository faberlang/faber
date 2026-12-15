//! Named-library resolution and interface-graph checking for `faber check-library`.
//!
//! A validated provider segment resolves under the ambient library home, including the embedded
//! Norma fallback supplied by `library::resolved_library_home`. Resolution may materialize that
//! fallback, reads manifests, and builds a `PackageSpec`; it does not infer provider identity from
//! manifest contents. `faber.toml` wins over `<home>/<name>/src`, even if malformed.
//! This route neither parses `cista.toml` nor searches lock/store roots.
//!
//! Manifest-backed inputs must declare library build kind. The spec's entry is widened to its
//! source root so package analysis seeds all `.fab` files there and follows their imports; `.proba`
//! tests are excluded. Target and locale policy come from package configuration. Analyzed HIR and
//! its companion tables stay inside `radix::program::analyze`; only diagnostics leave analysis.
//! No artifact is emitted, target tool launched, or user entry executed.
//!
//! The command prints checkout provenance to stdout only after resolution, diagnostics to stderr,
//! and `ok` when none are errors. Resolution failures select usage/config/no-input or the wrapped
//! diagnostic's exit class; analysis errors use `DATA_ERROR`. `commands/mod.rs` installs ambient
//! library policy before entry. This command does not pre-install embedded fallback as configured
//! state, so direct resolution can still report its embedded provenance accurately.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use radix::module::codegen::Target;
use radix::module::diagnostics::Diagnostic;
use radix::program::discovery::PackageSpec;
use radix::program::library::is_valid_provider_segment;

use crate::cli::CheckLibraryArgs;
use faber_cli::library::{
    LibraryRootRule, ResolvedLibraryHome, library_root_rule, resolved_library_home,
    specifier_identity,
};

/// Successful name-to-checkout resolution, not a certificate of successful semantic analysis.
///
/// `resolve_dev_library_from` constructs coherent paths and a source-root-wide entry. Callers that
/// construct or mutate this record themselves must preserve that relationship; analysis consumes
/// `spec`, whereas provenance rendering uses the other fields. Identity is not stored: use
/// `specifier_identity` on `name`, independently of the chosen root rule.
#[derive(Debug)]
pub(crate) struct DevLibraryCheckout {
    /// The provider name as given; also the import-specifier segment that
    /// identity is derived from.
    pub name: String,
    /// The resolved library home the checkout was found under.
    pub home: ResolvedLibraryHome,
    /// `<home>/<name>`: the provider's checkout directory.
    pub provider_repo: PathBuf,
    /// Directory the interface graph's `*.fab` files are collected from.
    pub source_root: PathBuf,
    /// Which root rule located the package (`faber.toml` or the `src`
    /// fallback).
    pub root_rule: LibraryRootRule,
    /// Package spec handed to package analysis, with the entry widened to
    /// the whole source root.
    pub spec: PackageSpec,
}

/// Failure before interface analysis, carrying display context and a sysexits class.
///
/// These variants do not contain partial analyzed HIR. `exit_status` classifies without exiting;
/// `into_message` consumes display context without printing. The command performs both effects.
#[derive(Debug)]
pub(crate) enum CheckLibraryError {
    /// Provider validation failed before filesystem access; maps to `USAGE`.
    InvalidName {
        /// Rejected segment, preserved for the message rather than joined onto a path.
        name: String,
    },
    /// Neither a configured home nor a usable embedded fallback resolved; maps to `CONFIG`.
    MissingLibraryHome,
    /// The selected provider path is not a directory, including metadata failure; `NO_INPUT`.
    UnknownProvider {
        /// Validated provider segment sought under `home`.
        name: String,
        /// Selected provider-parent directory, not the missing provider path.
        home: PathBuf,
    },
    /// Neither a manifest file nor a `src` directory selected a root; maps to `NO_INPUT`.
    MissingSourceRoot {
        /// Validated provider segment used for display.
        name: String,
        /// Existing checkout directory whose root could not be selected.
        provider_repo: PathBuf,
    },
    /// A parsed manifest's build kind is not `lib`; maps to `USAGE`.
    NotALibrary {
        /// Provider being checked, not necessarily the package manifest's name.
        name: String,
        /// Manifest build-kind spelling retained for the refusal message.
        kind: String,
    },
    /// Manifest/discovery failure whose structured arguments determine its exit class.
    Diagnostic(Box<Diagnostic>),
}

impl CheckLibraryError {
    /// The sysexits class of this failure.
    fn exit_status(&self) -> i32 {
        use faber_cli::exit_status;
        match self {
            Self::InvalidName { .. } | Self::NotALibrary { .. } => exit_status::USAGE,
            Self::MissingLibraryHome => exit_status::CONFIG,
            Self::UnknownProvider { .. } | Self::MissingSourceRoot { .. } => exit_status::NO_INPUT,
            Self::Diagnostic(diag) => exit_status::status_for_diagnostic(diag),
        }
    }

    /// The stderr message for this failure. Companion of
    /// `exit_status`; the command prints and exits with both.
    pub(super) fn into_message(self) -> String {
        match self {
            Self::InvalidName { name } => {
                if name
                    .strip_prefix("norma:")
                    .or_else(|| name.strip_prefix("faber:"))
                    .is_some_and(|module| !module.is_empty())
                {
                    format!("error: '{name}' is not a valid library provider name\nhint: use `faber doc {name}` to view the module API")
                } else {
                    format!("error: '{name}' is not a valid library provider name")
                }
            }
            Self::MissingLibraryHome => {
                "error: no library home; pass --library-home or set [paths] library_home in faber.toml to a directory containing provider checkouts".to_owned()
            }
            Self::UnknownProvider { name, home } => {
                format!(
                    "error: library '{name}' not found under library home {}",
                    home.display()
                )
            }
            Self::MissingSourceRoot {
                name,
                provider_repo,
            } => {
                format!(
                    "error: library '{name}' at {} has neither faber.toml nor src/",
                    provider_repo.display()
                )
            }
            Self::NotALibrary { name, kind } => {
                format!(
                    "error: '{name}' is a {kind} package, not a library; use `faber check` for application packages"
                )
            }
            Self::Diagnostic(diag) => format!("error: {}", diag.message),
        }
    }
}

/// Refuse a name that is not a valid provider segment (nonempty,
/// `[A-Za-z0-9_-]`) before any filesystem access.
fn validate_provider_name(name: &str) -> Result<(), CheckLibraryError> {
    if is_valid_provider_segment(name) {
        Ok(())
    } else {
        Err(CheckLibraryError::InvalidName {
            name: name.to_owned(),
        })
    }
}

/// Resolve `<name>` under the ambient home without installing fallback into shared state.
///
/// Rejects an invalid provider segment before consulting the home. Home selection may materialize
/// embedded support files; root resolution then reads filesystem metadata and any Faber manifest.
///
/// # Errors
///
/// Returns `InvalidName` for an invalid segment or `MissingLibraryHome` when neither a configured
/// home nor embedded fallback is available. Remaining failures are those of
/// `resolve_dev_library_from`. Nothing is printed and no process exits here.
pub(crate) fn resolve_dev_library(name: &str) -> Result<DevLibraryCheckout, CheckLibraryError> {
    validate_provider_name(name)?;
    let home = resolved_library_home().ok_or(CheckLibraryError::MissingLibraryHome)?;
    resolve_dev_library_from(name, home)
}

/// Resolve a validated provider under a caller-supplied home, retaining its provenance.
///
/// Paths are joined without canonicalization. The supplied home need not exist: metadata checks
/// below determine whether its provider checkout and source root are available. A present Faber
/// manifest owns the root decision; a malformed one does not fall back to `src`.
///
/// # Errors
///
/// Returns `InvalidName`, `UnknownProvider`, or `MissingSourceRoot` for invalid or absent input;
/// `NotALibrary` for a non-library manifest; or `Diagnostic` for manifest/package discovery errors.
/// It does not consult the ambient home, print messages, or install shared resolver settings.
pub(crate) fn resolve_dev_library_from(
    name: &str,
    home: ResolvedLibraryHome,
) -> Result<DevLibraryCheckout, CheckLibraryError> {
    validate_provider_name(name)?;
    let provider_repo = home.path.join(name);
    if !provider_repo.is_dir() {
        return Err(CheckLibraryError::UnknownProvider {
            name: name.to_owned(),
            home: home.path,
        });
    }
    let root_rule =
        library_root_rule(&provider_repo).ok_or_else(|| CheckLibraryError::MissingSourceRoot {
            name: name.to_owned(),
            provider_repo: provider_repo.clone(),
        })?;
    let spec = spec_for_root_rule(name, &provider_repo, root_rule)?;
    Ok(DevLibraryCheckout {
        name: name.to_owned(),
        home,
        provider_repo,
        source_root: spec.source_root.clone(),
        root_rule,
        spec,
    })
}

/// Build the package spec for the located root.
///
/// A `faber.toml` root must declare `build.kind = "lib"` — an application
/// package is refused — and its spec's entry widens to the whole source root
/// so analysis covers the full interface graph. A `src/` fallback root has
/// no manifest: the spec marks it manifest-less with `src/` as both source
/// root and entry. `name` is display context only; package discovery and manifest validation stay
/// with `faber_cli::package`. Reading/discovery failures become `Diagnostic`; a non-library build
/// kind becomes `NotALibrary`. A selected manifest is never retried as a source-only checkout.
fn spec_for_root_rule(
    name: &str,
    provider_repo: &Path,
    root_rule: LibraryRootRule,
) -> Result<PackageSpec, CheckLibraryError> {
    match root_rule {
        LibraryRootRule::FaberToml => {
            let manifest_path = provider_repo.join("faber.toml");
            let manifest = faber_cli::package::read_manifest(&manifest_path)
                .map_err(CheckLibraryError::Diagnostic)?;
            if manifest.build.kind != "lib" {
                return Err(CheckLibraryError::NotALibrary {
                    name: name.to_owned(),
                    kind: manifest.build.kind,
                });
            }
            let mut spec = faber_cli::package::discover_package(provider_repo)
                .map_err(CheckLibraryError::Diagnostic)?;
            // Full interface graph: every `*.fab` under the source root, not
            // an application entry. This is not `faber check` package mode.
            spec.entry = spec.source_root.clone();
            Ok(spec)
        }
        LibraryRootRule::SrcFallback => {
            let source_root = provider_repo.join("src");
            Ok(PackageSpec {
                package_root: provider_repo.to_path_buf(),
                source_root: source_root.clone(),
                entry: source_root,
                templates: BTreeMap::new(),
                manifest_backed: false,
                explicit_file_input: false,
                entry_import_dir: None,
            })
        }
    }
}

/// The `key=value` header `faber check-library` prints before analysis:
/// resolved home and provenance, name, specifier identity, source root, and
/// root rule, one per line. This only constructs text: it does not probe the checkout or print.
/// Values use display path spellings without escaping, and provider identity is derived from
/// `name`, never from `spec` or the checkout's manifest.
pub(crate) fn render_checkout(checkout: &DevLibraryCheckout) -> String {
    format!(
        "library_home={}\nlibrary_home_source={}\nname={}\nidentity={}\nroot={}\nroot_rule={}\n",
        checkout.home.path.display(),
        checkout.home.source.as_key(),
        checkout.name,
        specifier_identity(&checkout.name).as_key(),
        checkout.source_root.display(),
        checkout.root_rule.as_key(),
    )
}

/// The compilation target to check against: the manifest `[build] target`
/// when a `faber.toml` root declares one, else the default (`MirClif`). A
/// manifest that cannot be read propagates its diagnostic; the `src`
/// fallback root has no manifest to consult.
pub(super) fn check_target(
    provider_repo: &Path,
    root_rule: LibraryRootRule,
) -> Result<Target, Box<Diagnostic>> {
    if root_rule != LibraryRootRule::FaberToml {
        return Ok(Target::MirClif);
    }
    match faber_cli::package::manifest_build_target_for_input(provider_repo)? {
        Some(target) => Ok(target),
        None => Ok(Target::MirClif),
    }
}

/// Analyze the library interface graph and return its diagnostics, warnings
/// included. `.proba` test sources are not part of the graph, and an empty diagnostic vector
/// means no reported problems, not that code was emitted or MIR lowered. The checkout must retain
/// its resolution-time path/spec coherence; this function does not repeat provider validation.
///
/// Reads source files, manifests, locale data, and import interfaces via package analysis. Target
/// and locale setup failures return a one-element vector; resolver and analysis failures retain
/// their diagnostic vectors. No diagnostics are printed here, and warnings remain non-fatal for
/// the command's later decision.
#[allow(dead_code)]
pub(crate) fn check_dev_library(checkout: &DevLibraryCheckout) -> Vec<Diagnostic> {
    check_dev_library_with_policy(
        checkout,
        None,
        radix::module::driver::DiagnosticPolicy::default(),
    )
    .0
}

pub(crate) fn check_dev_library_with_policy(
    checkout: &DevLibraryCheckout,
    diagnostics_locale: Option<&str>,
    diagnostic_policy: radix::module::driver::DiagnosticPolicy,
) -> (Vec<Diagnostic>, Option<radix::module::locale::LocalePack>) {
    // Locale resolution probes the manifest for a faber.toml root; a src/
    // fallback root has no manifest, so the source root stands in as the
    // probe path.
    let locale_input = match checkout.root_rule {
        LibraryRootRule::FaberToml => checkout.provider_repo.as_path(),
        LibraryRootRule::SrcFallback => checkout.source_root.as_path(),
    };
    let target = match check_target(&checkout.provider_repo, checkout.root_rule) {
        Ok(target) => target,
        Err(diag) => return (vec![*diag], None),
    };
    let (config, locale_pack) = match faber_cli::package::config_with_locale(
        target,
        locale_input,
        None,
        diagnostics_locale,
    ) {
        Ok(pair) => pair,
        Err(diag) => return (vec![*diag], None),
    };
    let effective_policy =
        match faber_cli::package::resolve_diagnostic_policy(&diagnostic_policy, locale_input) {
            Ok(policy) => policy,
            Err(diag) => return (vec![*diag], locale_pack),
        };
    let config = config.with_diagnostic_policy(effective_policy);
    let resolver = match faber_cli::package::library_resolver_for_package(
        &config,
        &checkout.spec.package_root,
    ) {
        Ok(resolver) => resolver,
        Err(diagnostics) => return (diagnostics, locale_pack),
    };
    let mut diagnostics = match radix::program::analyze::analyze_package_spec(
        &config,
        checkout.spec.clone(),
        &resolver,
        // No .proba sources and no test filter: the interface graph alone.
        false,
        None,
        &faber_cli::package::faber_analysis_seams(),
    ) {
        Ok(program) => program.diagnostics,
        Err(diagnostics) => diagnostics,
    };
    radix::program::analyze::apply_remaining_diagnostic_policy(
        &mut diagnostics,
        &config.diagnostic_policy,
    );
    (diagnostics, locale_pack)
}

/// Run `faber library check`: resolve the named library, print the checkout
/// header, analyze the interface graph, and print its diagnostics. Exits 0
/// after `ok: <name>` when no diagnostic is an error, and with the classed
/// resolution status or `DATA_ERROR` otherwise; nothing is analyzed when
/// resolution fails. `args.library` has already been applied by dispatch: this handler resolves
/// the ambient home rather than reapplying the flag. Successful completion returns normally;
/// failures terminate the process. Output uses ordinary print macros, not a returned I/O result.
pub(super) fn cmd_check_library(args: &CheckLibraryArgs) {
    super::validate_diagnostic_args(&args.diagnostics);
    let checkout = match resolve_dev_library(&args.name) {
        Ok(checkout) => checkout,
        Err(err) => {
            let status = err.exit_status();
            eprintln!("{}", err.into_message());
            std::process::exit(status);
        }
    };
    print!("{}", render_checkout(&checkout));

    let (diagnostics, locale_pack) = check_dev_library_with_policy(
        &checkout,
        args.diagnostics.diagnostics_locale.as_deref(),
        args.diagnostics.diagnostic_policy(),
    );
    let has_errors = diagnostics.iter().any(Diagnostic::is_error);
    faber_cli::postprocess::print_diagnostics(
        &diagnostics,
        args.diagnostics.diagnostic_mode(),
        locale_pack.as_ref(),
    );
    if !has_errors {
        eprintln!("ok: {}", checkout.name);
    } else {
        faber_cli::exit_status::exit_data_error();
    }
}
