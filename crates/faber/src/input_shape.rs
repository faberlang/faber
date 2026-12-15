//! Input-shape routing and locale-flag eligibility for CLI commands.
//!
//! These checks inspect argument strings and filesystem metadata, not source or manifest contents.
//! A package-shaped path is only a routing hint: discovery and diagnostics belong to `package`.
//! Missing extensionless paths deliberately take the package route so discovery can explain the
//! missing package. Reader-locale overrides require one package path or `.fab` entry; diagnostic
//! locale overrides additionally allow stdin, whose packs are resolved without package discovery.
//! No files are written and no diagnostics are emitted here; callers render returned error text.
//! Results describe the filesystem at the time of the probe, not a reservation or containment
//! check. Command handlers must still validate input count, discover packages, and load locales.

/// Decide whether the first input should take the package-discovery route.
///
/// Accepts an existing directory, a path named `faber.toml` (even if absent), or a missing path
/// without an extension. Empty input and `-` (stdin) return `false`; later inputs are not examined.
/// `true` does not prove a package exists or that the input list has a valid length. Relative
/// paths are interpreted against the process working directory. Metadata errors are treated as
/// false by `Path::is_dir`/`Path::exists`; an inaccessible extensionless path can therefore also
/// reach discovery as a missing package.
/// `_force_package` is currently ignored, including for stdin and ordinary source files.
pub fn verify_input_is_package_shaped(input: &[String], _force_package: bool) -> bool {
    let Some(first) = input.first() else {
        return false;
    };
    if first == "-" {
        return false;
    }
    let path = std::path::Path::new(first);
    // Let discovery produce the useful package diagnostic even when the extensionless path
    // cannot be opened. Requiring an existing manifest here would send that case to file parsing.
    path.is_dir()
        || path.file_name().is_some_and(|name| name == "faber.toml")
        || (!path.exists() && path.extension().is_none())
}

/// Require exactly one package-shaped path or a case-sensitive `.fab` extension.
///
/// The extension check does not require an existing file. Stdin is excluded because it has no
/// package or entry-file context for these reader-locale overrides.
pub(crate) fn locale_supports_input(input: &[String], force_package: bool) -> bool {
    if input.len() != 1 {
        return false;
    }
    if verify_input_is_package_shaped(input, force_package) {
        return true;
    }
    let Some(first) = input.first() else {
        return false;
    };
    if first == "-" {
        return false;
    }
    std::path::Path::new(first)
        .extension()
        .is_some_and(|ext| ext == "fab")
}

/// Reader-locale eligibility for `faber check`, which also accepts a single stdin marker.
///
/// Other commands keep [`locale_without_package_error`]: stdin has no package for `run`,
/// `build`, or `test`. `check -` reads one program, so `--locale` selects that program's
/// reader pack (embedded, no discovery) instead of exiting usage. Multiple inputs and
/// non-entry files are unchanged.
pub fn check_locale_without_package_error(
    locale: Option<&str>,
    input: &[String],
    force_package: bool,
) -> Option<String> {
    if input.len() == 1 && input[0] == "-" {
        return None;
    }
    locale_without_package_error(locale, input, force_package)
}

/// Return a reader-locale flag error for an unsupported input shape.
///
/// `None` means no override was supplied or the shape is accepted, not that the locale or package
/// is valid. Without an override, no filesystem probe is made. `Some` contains display-ready CLI
/// error text without an `error:` prefix. Locale spelling and emptiness are not checked here;
/// `force_package` has the same currently ignored meaning as in
/// [`verify_input_is_package_shaped`].
pub fn locale_without_package_error(
    locale: Option<&str>,
    input: &[String],
    force_package: bool,
) -> Option<String> {
    let locale = locale?;
    if locale_supports_input(input, force_package) {
        return None;
    }
    Some(format!(
        "--locale {locale} requires a package path or .fab entry file"
    ))
}

/// Return a diagnostic-locale flag error for an unsupported input shape.
///
/// Accepts exactly one stdin marker (`-`), package-shaped path, or `.fab` entry. Stdin uses
/// embedded packs without package discovery. `None` means the flag is absent or the shape is
/// accepted; `Some` is display-ready error text without an `error:` prefix. With no override or
/// exactly one stdin marker no filesystem metadata is queried. This does not validate the locale
/// or read a pack.
/// `force_package` does not change eligibility, as in [`verify_input_is_package_shaped`].
pub fn diagnostics_locale_without_package_error(
    locale: Option<&str>,
    input: &[String],
    force_package: bool,
) -> Option<String> {
    let locale = locale?;
    if input.len() == 1 && input[0] == "-" {
        return None;
    }
    if locale_supports_input(input, force_package) {
        return None;
    }
    Some(format!(
        "--diagnostics-locale {locale} requires a package path or .fab entry file (or stdin)"
    ))
}
