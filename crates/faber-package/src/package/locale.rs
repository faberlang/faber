//! Product reader-pack selection and independent diagnostic-pack configuration.
//!
//! Package discovery supplies paths and validated manifest context; this module selects a
//! reader id from trimmed CLI text, the manifest, then `en`. An applicable manifest pack path
//! or package-local `locale/<id>.toml` wins over embedded data. Once selected, a file's load
//! failure or metadata-id mismatch is an error, not an invitation to change reader language.
//! Selection paths are lexically normalized, not confined to the package by canonicalization.
//!
//! Outputs are owned locale packs and driver `Config` values, not source syntax or analyzed
//! HIR. A CLI reader pack is explicit in `Config`; a package/default pack is not, leaving
//! per-file frontmatter to `radix-program` source loading and the module driver. Frontmatter
//! filesystem lookup uses the driver's locale root, not this module's package-file layout.
//! A diagnostic override affects only the returned rendering pack; later per-file reader
//! selection does not update it. Build and emit commands choose the appropriate entry point.
//!
//! Discovery and pack selection can read files repeatedly; results are not an atomic snapshot.
//! Embedded decoding/caching lives in `embedded_locale.rs`. Failures return boxed diagnostics
//! without rendering, exiting, writing files, or launching processes. Conversion targets and
//! stdin emit packs bypass package lookup; file-input emit selection still consults it.

use radix::module::codegen::Target;
use radix::module::diagnostics::Diagnostic;
use radix::module::driver::{Config, LocalePackLoader};
use radix::module::locale::LocalePack;
use std::path::{Path, PathBuf};

use super::discover_package;
use super::embedded_locale::{EMBEDDED_LOCALE_IDS, EmbeddedLocaleError, load_embedded_locale_pack};
use super::manifest::{FaberManifest, manifest_for_spec};
use radix::program::discovery::PackageSpec;
use radix::program::paths::normalize_path;

/// Product reader default when no command/package locale is selected.
///
/// This is an embedded pack id, not a diagnostic-only language setting or an
/// explicit override of a source file's frontmatter.
pub const DEFAULT_CODE_LOCALE: &str = "en";

/// Load a command-wide conversion target from the embedded reader-pack set.
///
/// `locale` is used exactly as supplied: this entry point neither trims it nor
/// consults package files. Returns an owned pack (possibly cloned from the
/// embedded loader's process cache), so conversion targets cannot vary with the
/// first input package. Unlike package selection, it does not recheck the pack id.
///
/// # Errors
///
/// Returns a configuration diagnostic for an unknown id, decompression, UTF-8,
/// parse, or pack-validation failure. The diagnostic names the requested locale
/// and available embedded ids; it has no input file attached here.
pub fn embedded_conversion_locale_pack(locale: &str) -> Result<LocalePack, Box<Diagnostic>> {
    crate::library::install_stdlib_bundle();
    let mut pack = load_embedded_locale_pack(locale)
        .map_err(|err| Box::new(embedded_load_diagnostic(locale, &err)))?;
    prepare_embedded_reader(&mut pack)?;
    Ok(pack)
}

fn prepare_embedded_reader(pack: &mut LocalePack) -> Result<(), Box<Diagnostic>> {
    radix_program::stdlib_bundle::prepare_embedded_reader(pack).map_err(|err| {
        Box::new(crate::exit_status::config_diagnostic_error(
            radix::module::locale::format_locale_pack_load_error(&err),
        ))
    })
}

/// Stable embedded-id listing for diagnostics, without probing package-local packs.
fn embedded_locales_list() -> String {
    EMBEDDED_LOCALE_IDS.join(", ")
}

/// Wrap any embedded decode/load failure with configuration status and actionable ids.
fn embedded_load_diagnostic(locale: &str, err: &EmbeddedLocaleError) -> Diagnostic {
    let embedded_locales = embedded_locales_list();
    crate::exit_status::config_diagnostic_error(format!(
        "failed to load reader locale '{locale}': {err}\n\
         next action: choose one of the embedded reader locales ({embedded_locales})"
    ))
    .with_arg("locale", locale.to_owned())
    .with_arg("embedded_locales", embedded_locales)
}

/// Expose embedded reader packs through the driver's `LocalePackLoader` seam.
///
/// Constructing the loader does not load a pack. Later frontmatter resolution invokes
/// it only when no configured root has a pack file for the id (or no root is configured).
/// A present but invalid filesystem pack is authoritative and does not fall through here.
/// This lets installed binaries honor declared locales without a checkout while preserving
/// filesystem overrides. The callback uses exact ids, ignores package overrides, and returns
/// decode/validation failures as strings for the driver's locale diagnostic. Successful
/// loads share the embedded loader's process cache; the callback adds no identity recheck.
pub fn embedded_locale_pack_loader() -> LocalePackLoader {
    LocalePackLoader::new(|locale| {
        crate::library::install_stdlib_bundle();
        let mut pack = load_embedded_locale_pack(locale).map_err(|err| err.to_string())?;
        radix_program::stdlib_bundle::prepare_embedded_reader(&mut pack)
            .map_err(|err| err.to_string())?;
        Ok(pack)
    })
}

/// Build a product driver config with embedded reader packs and no build-tree locale root.
pub fn product_locale_base() -> Config {
    crate::library::install_stdlib_bundle();
    Config::default()
        .with_embedded_norma_sources(radix_program::stdlib_bundle::stdlib_source_overlay())
        .with_faber_version(env!("CARGO_PKG_VERSION"))
        .without_locale_root()
        .with_locale_pack_loader(embedded_locale_pack_loader())
}

/// Build a default driver config without discovering a package or reading a manifest.
///
/// Installs `target`, the embedded frontmatter loader, and the product-default
/// `en` pack. That pack is a non-explicit session default, so downstream source
/// frontmatter can replace it. Does not qualify target availability, discover a development
/// locale root, or return a separate diagnostic pack; callers may render through
/// `config.locale_pack` and opt into a filesystem root separately.
///
/// # Errors
///
/// Returns the embedded-load configuration diagnostic if the default pack cannot
/// be decoded or validated; no fallback reader language is substituted.
pub fn default_config_with_locale(target: Target) -> Result<Config, Box<Diagnostic>> {
    let pack = embedded_conversion_locale_pack(DEFAULT_CODE_LOCALE)?;
    Ok(product_locale_base()
        .with_target(target)
        .with_locale_pack(pack))
}

/// Build a package-aware driver config and an independently selected rendering pack.
///
/// `input` must be discoverable as a package/source input. Reader selection is
/// CLI id, manifest id, then `en`, loaded by `load_locale_pack_for_input`.
/// `Some(cli_locale)` marks the resulting pack explicit so it wins over source
/// frontmatter; without it the pack remains a session default. This function
/// does not read frontmatter itself. The target is installed without an
/// availability check, and the embedded frontmatter loader is always installed.
///
/// A diagnostics override loads a message pack separately without changing the
/// reader config. With no override, the selected reader pack is cloned for
/// rendering, not the pack a later per-file frontmatter decision might select.
/// The optional result follows the resolver API; current successful reader
/// resolution always yields a pack, so this function currently returns `Some`
/// for rendering as well. It does not itself render messages.
///
/// # Errors
///
/// Returns structured discovery/manifest or pack-selection diagnostics, including
/// empty CLI ids, missing/invalid packs, and selected pack-id mismatch. Reader
/// resolution precedes diagnostic selection, so its failures take priority.
pub fn config_with_locale(
    target: Target,
    input: &Path,
    cli_locale: Option<&str>,
    cli_diagnostics_locale: Option<&str>,
) -> Result<(Config, Option<LocalePack>), Box<Diagnostic>> {
    let (code_pack, manifest_edition) = load_locale_pack_and_edition_for_input(input, cli_locale)?;
    let base = product_locale_base().with_target(target);
    let base = match manifest_edition {
        Some(edition) => base.with_edition(edition),
        None => base,
    };
    // The explicit bit, not the presence of a pack, decides whether source frontmatter
    // can replace this session default. Message-locale selection must not set that bit.
    let config = match code_pack.as_ref() {
        Some(pack) => match cli_locale {
            Some(_) => base.with_resolved_locale_pack(pack.clone()),
            None => base.with_locale_pack(pack.clone()),
        },
        None => base,
    };
    let diagnostic_pack =
        resolve_diagnostics_locale_pack(input, cli_diagnostics_locale, code_pack.as_ref())?;
    Ok((config, diagnostic_pack))
}

/// Build locale configuration for the single-file compiler route with CLI locale flags.
///
/// A reader override uses `config_with_locale` and is explicit over frontmatter.
/// A diagnostics-only override instead retains the same non-explicit English
/// reader default as a build with no locale flags; it must not import a package's
/// manifest locale as a side effect of changing message rendering. The build command calls
/// this helper only when a locale flag is present; its no-flag route uses
/// `default_config_with_locale` directly. A direct call here with neither flag instead
/// follows `config_with_locale`. Adds a development filesystem locale root when discoverable,
/// while retaining the embedded loader for installations without that root.
///
/// # Errors
///
/// Returns default-pack, package-aware locale, or diagnostic-pack resolution
/// failures. The diagnostics-only stdin case uses embedded packs without discovery.
pub(super) fn single_file_build_config_with_locale(
    target: Target,
    input: &Path,
    cli_locale: Option<&str>,
    cli_diagnostics_locale: Option<&str>,
) -> Result<(Config, Option<LocalePack>), Box<Diagnostic>> {
    // A diagnostics-only override must leave the single-file code config on
    // the same path as a build with no locale flags. In particular, resolving
    // the diagnostics pack must not make package-manifest locale selection an
    // accidental code-locale override.
    if cli_locale.is_none() && cli_diagnostics_locale.is_some() {
        let config = default_config_with_locale(target)?;
        let diagnostic_pack = resolve_diagnostics_locale_pack(
            input,
            cli_diagnostics_locale,
            config.locale_pack.as_ref(),
        )?;
        return Ok((config, diagnostic_pack));
    }

    let (config, diagnostic_pack) =
        config_with_locale(target, input, cli_locale, cli_diagnostics_locale)?;
    Ok((config, diagnostic_pack))
}

/// Build locale configuration for a `--no-package` route using embedded packs only.
pub fn no_package_config_with_locale(
    target: Target,
    cli_locale: Option<&str>,
    cli_diagnostics_locale: Option<&str>,
) -> Result<(Config, Option<LocalePack>), Box<Diagnostic>> {
    let config = match cli_locale {
        Some(locale) => {
            let trimmed = locale.trim();
            if trimmed.is_empty() {
                return Err(Box::new(
                    crate::exit_status::usage_diagnostic_error("--locale must not be empty")
                        .with_arg("flag", "--locale"),
                ));
            }
            let pack = embedded_conversion_locale_pack(trimmed)?;
            product_locale_base()
                .with_target(target)
                .with_resolved_locale_pack(pack)
        }
        None => default_config_with_locale(target)?,
    };
    let diagnostic_pack = resolve_diagnostics_locale_pack(
        Path::new("-"),
        cli_diagnostics_locale,
        config.locale_pack.as_ref(),
    )?;
    Ok((config, diagnostic_pack))
}

/// Select a rendering pack without mutating the supplied reader pack or config.
///
/// `Some(cli_diagnostics_locale)` is trimmed and resolved as an explicit locale:
/// stdin (`input == "-"`) uses embedded data, other inputs use package-aware file
/// selection. Without an override, clone `code_pack`; `None` then means rendering
/// should use catalog English, not that a pack load failed or is pending. This is an owned
/// snapshot for message rendering; it does not follow subsequent source-frontmatter choices.
/// Package-aware overrides can use the manifest pack only when its raw locale id exactly
/// matches the trimmed override, just as reader selection does.
///
/// # Errors
///
/// Returns a usage diagnostic for an empty override, or propagates discovery,
/// manifest, embedded/file pack loading, and pack-id mismatch diagnostics.
pub(crate) fn resolve_diagnostics_locale_pack(
    input: &Path,
    cli_diagnostics_locale: Option<&str>,
    code_pack: Option<&LocalePack>,
) -> Result<Option<LocalePack>, Box<Diagnostic>> {
    if let Some(locale) = cli_diagnostics_locale {
        let trimmed = locale.trim();
        if trimmed.is_empty() {
            return Err(Box::new(
                crate::exit_status::usage_diagnostic_error(
                    "--diagnostics-locale must not be empty",
                )
                .with_arg("flag", "--diagnostics-locale"),
            ));
        }
        if input == Path::new("-") {
            return embedded_conversion_locale_pack(trimmed).map(Some);
        }
        return load_locale_pack_for_input(input, Some(trimmed));
    }
    Ok(code_pack.cloned())
}

/// Discover an input's package context and load its selected reader pack.
///
/// Selection uses a nonempty trimmed CLI id, otherwise the trimmed manifest id,
/// otherwise `DEFAULT_CODE_LOCALE`. Does not inspect source frontmatter. File
/// precedence is an applicable manifest pack path, then an existing
/// `locale/<id>.toml` under the selection root, then the embedded pack. The root
/// is the manifest's parent for manifest-backed inputs and the discovered source
/// root for manifestless inputs. A CLI id differing from the manifest's authored
/// id bypasses its pack path, but may still select a package-local file. The applicability
/// comparison uses the raw manifest id: a whitespace-padded manifest id can select its pack
/// without a CLI override but fail to match an otherwise equivalent trimmed CLI id.
///
/// A chosen file is authoritative: unreadable/invalid content fails rather than
/// falling back to embedded data. Every loaded pack id must equal the selected
/// id exactly. Only the conventional package-local candidate is existence-probed before
/// selection; an explicit manifest path is attempted even when missing. A failed existence
/// probe can therefore choose embedded data, unlike a failed load of an already-selected file.
/// Success currently always returns `Some(pack)`; `None` is retained
/// in the signature for consumers accepting an optional locale loader result.
/// This function does not mark any driver config explicit; its caller does that.
///
/// # Errors
///
/// Returns package discovery/manifest failures, a usage diagnostic for an empty
/// CLI id, or configuration diagnostics for missing/invalid packs and mismatched ids.
/// Discovery (including product validation of a present manifest) precedes CLI-id validation.
/// `manifest_for_spec` then rereads without repeating semantic validation: a vanished validated
/// manifest is an error, but these separate reads do not guarantee an unchanged manifest.
pub fn load_locale_pack_for_input(
    input: &Path,
    cli_locale: Option<&str>,
) -> Result<Option<LocalePack>, Box<Diagnostic>> {
    let (pack, _) = load_locale_pack_and_edition_for_input(input, cli_locale)?;
    Ok(pack)
}

fn load_locale_pack_and_edition_for_input(
    input: &Path,
    cli_locale: Option<&str>,
) -> Result<(Option<LocalePack>, Option<radix::diagnostics::Edition>), Box<Diagnostic>> {
    // Embedded Norma modules have virtual paths and use the English reader surface.
    if input.starts_with("<faber-embedded-stdlib>") {
        let locale = cli_locale.unwrap_or(DEFAULT_CODE_LOCALE);
        return Ok((Some(embedded_conversion_locale_pack(locale)?), None));
    }
    let spec = discover_package(input)?;
    // Preserve discovery's manifest-backed distinction: a vanished validated
    // manifest is an error, not permission to silently change locale policy.
    let manifest = manifest_for_spec(&spec)?;
    let manifest_path = spec
        .manifest_backed
        .then(|| spec.package_root.join(super::MANIFEST_FILE));
    let package_root = package_root_for_selection(&spec, manifest_path.as_deref());

    let locale = selected_locale(cli_locale, manifest.as_ref())?;
    let pack =
        load_selected_locale_pack(input, &package_root, &locale, cli_locale, manifest.as_ref())?;
    let edition = match manifest.as_ref() {
        Some(manifest) => Some(radix::program::manifest::manifest_edition(
            &manifest.package.edition,
            manifest_path.as_deref().unwrap_or(input),
        )?),
        None => None,
    };
    Ok((Some(pack), edition))
}

/// Choose an id without loading it: trimmed CLI value, manifest value, then `en`.
///
/// Only an empty CLI value is rejected here; manifest validation and subsequent
/// pack loading own other invalid or unknown ids. Manifest text is trimmed but an explicitly
/// empty manifest id is not replaced by `en` here. No case/alias normalization occurs.
fn selected_locale<'a>(
    cli_locale: Option<&'a str>,
    manifest: Option<&'a FaberManifest>,
) -> Result<String, Box<Diagnostic>> {
    if let Some(locale) = cli_locale {
        let trimmed = locale.trim();
        if trimmed.is_empty() {
            return Err(Box::new(
                crate::exit_status::usage_diagnostic_error("--locale must not be empty")
                    .with_arg("flag", "--locale"),
            ));
        }
        return Ok(trimmed.to_owned());
    }

    let manifest_locale = manifest
        .and_then(|manifest| manifest.locale.locale.as_deref())
        .map(str::trim)
        .map(str::to_owned);

    Ok(manifest_locale.unwrap_or_else(|| DEFAULT_CODE_LOCALE.to_owned()))
}

/// Load one authoritative file selection or the embedded pack, requiring exact id equality.
/// File failures propagate unchanged; embedded failures gain the input path.
fn load_selected_locale_pack(
    input: &Path,
    package_root: &Path,
    locale: &str,
    cli_locale: Option<&str>,
    manifest: Option<&FaberManifest>,
) -> Result<LocalePack, Box<Diagnostic>> {
    crate::library::install_stdlib_bundle();
    if let Some(pack_path) = file_locale_pack_path(package_root, locale, cli_locale, manifest) {
        let mut pack = load_locale_pack_from_file(input, locale, &pack_path)?;
        radix_program::stdlib_bundle::merge_norma_locale(&mut pack).map_err(|err| {
            Box::new(crate::exit_status::config_diagnostic_error(
                radix::module::locale::format_locale_pack_load_error(&err),
            ))
        })?;
        return Ok(pack);
    }
    let mut pack = load_embedded_locale_pack(locale).map_err(|err| {
        Box::new(embedded_load_diagnostic(locale, &err).with_file(input.display().to_string()))
    })?;
    if pack.metadata.id != locale {
        return Err(Box::new(
            crate::exit_status::config_diagnostic_error(format!(
                "reader locale '{locale}' selected embedded pack with id '{}'",
                pack.metadata.id
            ))
            .with_file(input.display().to_string()),
        ));
    }
    prepare_embedded_reader(&mut pack)?;
    Ok(pack)
}

/// Choose a normalized pack path, or `None` to select embedded data.
///
/// Honor `[locale] pack` when there is no CLI override or the manifest's raw id
/// exactly equals the selected id; the pack path is trimmed but that id comparison
/// is not. Otherwise try `locale/<locale>.toml` if it exists. Manifest pack paths
/// are selected even when absent. Normalization is lexical, not canonicalization
/// or a containment check; file loading owns the eventual I/O/validation failure. The two
/// file layouts here are not the driver's `<locale_root>/<id>/pack.toml` frontmatter layout.
fn file_locale_pack_path(
    package_root: &Path,
    locale: &str,
    cli_locale: Option<&str>,
    manifest: Option<&FaberManifest>,
) -> Option<PathBuf> {
    let manifest_pack = manifest.and_then(|manifest| {
        let manifest_locale = manifest.locale.locale.as_deref();
        if cli_locale.is_none() || manifest_locale == Some(locale) {
            manifest.locale.pack.as_deref().map(str::trim)
        } else {
            None
        }
    });

    if let Some(pack) = manifest_pack {
        return Some(normalize_path(&package_root.join(pack)));
    }

    let package_pack = normalize_path(&package_root.join("locale").join(format!("{locale}.toml")));
    package_pack.exists().then_some(package_pack)
}

/// Parse/validate a selected file and reject a metadata id differing from `locale`.
///
/// Load failures identify the input, requested locale, and pack path; id mismatch
/// also fails with configuration status. A bad override must not silently change
/// the source's language by falling back to another pack.
fn load_locale_pack_from_file(
    input: &Path,
    locale: &str,
    pack_path: &Path,
) -> Result<LocalePack, Box<Diagnostic>> {
    let pack = LocalePack::from_toml_path(pack_path).map_err(|err| {
        Box::new(
            crate::exit_status::config_diagnostic_error(format!(
                "failed to load reader locale '{locale}' pack '{}': {err}\n\
                 next action: fix the package pack path",
                pack_path.display()
            ))
            .with_file(input.display().to_string())
            .with_arg("locale", locale.to_owned())
            .with_arg("pack", pack_path.display().to_string()),
        )
    })?;

    if pack.metadata.id != locale {
        return Err(Box::new(
            crate::exit_status::config_diagnostic_error(format!(
                "reader locale '{locale}' selected pack '{}' with id '{}'",
                pack_path.display(),
                pack.metadata.id
            ))
            .with_file(input.display().to_string()),
        ));
    }

    Ok(pack)
}

/// Use the manifest parent when present, else the discovered source root for loose inputs.
/// This is the pack-selection base, not necessarily `PackageSpec::package_root`.
fn package_root_for_selection(spec: &PackageSpec, manifest_path: Option<&Path>) -> PathBuf {
    manifest_path
        .and_then(Path::parent)
        .map_or_else(|| spec.source_root.clone(), normalize_path)
}

/// Resolve a CLI reader locale to a pack for single-file emit while retaining
/// the structured diagnostic produced by package discovery and locale loading.
///
/// Chooses the first nonempty input other than `-` as the package context;
/// later paths do not influence this command-wide selection. If none exists
/// (including an empty input list), treat input as stdin and use embedded data.
/// The CLI locale is trimmed; omission selects `en` and passes it as an explicit
/// id to file resolution, so the manifest does not choose a different reader id.
/// An applicable manifest pack path or package-local pack can still supply it.
/// Success currently always contains `Some(pack)`; it never uses `None` to
/// represent stdin, missing input, or a failed load.
///
/// # Errors
///
/// Returns an error when `--locale` is empty, when a file input fails package
/// or locale-pack resolution (a missing package path is reported specifically),
/// or when the embedded pack for the locale cannot be loaded for stdin. Empty CLI text is
/// rejected before discovery. A failed file-input resolution is reclassified as a missing
/// package path only when a metadata probe returns `NotFound`; other probe errors preserve
/// the original diagnostic.
pub fn locale_pack_for_emit_with_diagnostic(
    input: &[String],
    cli_locale: Option<&str>,
) -> Result<Option<LocalePack>, Box<Diagnostic>> {
    let locale = match cli_locale {
        Some(locale) if locale.trim().is_empty() => {
            return Err(Box::new(crate::exit_status::usage_diagnostic_error(
                "--locale must not be empty",
            )));
        }
        Some(locale) => locale.trim(),
        None => DEFAULT_CODE_LOCALE,
    };

    if let Some(path) = input.iter().find(|s| !s.is_empty() && s.as_str() != "-") {
        let path = Path::new(path);
        return match load_locale_pack_for_input(path, Some(locale)) {
            Err(_diagnostic) if path_is_missing(path) => {
                Err(super::missing_package_path_diagnostic(path))
            }
            result => result,
        };
    }

    // Stdin: no package context, use the embedded pack for the locale.
    load_embedded_locale_pack(locale)
        .map(Some)
        .map_err(|err| Box::new(embedded_load_diagnostic(locale, &err)))
}

/// Select the same emit reader pack while reducing failures to their message text.
///
/// Input precedence, stdin handling, and the always-`Some` success behavior are
/// those of `locale_pack_for_emit_with_diagnostic`. This compatibility surface
/// discards diagnostic code, issue, file, and arguments; CLI callers use the
/// structured entry point instead. It does not render or localize the message.
///
/// # Errors
///
/// Returns the diagnostic message when [`locale_pack_for_emit_with_diagnostic`]
/// fails.
pub fn locale_pack_for_emit(
    input: &[String],
    cli_locale: Option<&str>,
) -> Result<Option<LocalePack>, String> {
    // Reuse the diagnostic's authored message, not Display output: this legacy adapter
    // intentionally drops structured context rather than rendering a localized diagnostic.
    locale_pack_for_emit_with_diagnostic(input, cli_locale)
        .map_err(|diagnostic| diagnostic.message.clone())
}

/// Distinguish a missing input from permission/other metadata failures before reclassification.
fn path_is_missing(path: &Path) -> bool {
    matches!(
        std::fs::metadata(path),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound
    )
}

/// Return owned reader-locale ids in the embedded set's fixed order.
///
/// Does not probe or decode packs, scan package overrides, or list every locale
/// that a filesystem pack could provide. Used for command-wide conversion/error
/// choices whose availability must not depend on a package.
pub fn available_locales() -> Vec<String> {
    EMBEDDED_LOCALE_IDS
        .iter()
        .map(|id| (*id).to_owned())
        .collect()
}

#[cfg(test)]
#[path = "locale_test.rs"]
mod tests;
