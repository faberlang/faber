//! Small shared process helpers used by both `faber-ir-driver` and `faber-cli-core`.

use faber_package::{exit_status, library, package};
use radix::services::DiagnosticMode;

/// Install library lookup policy after a command has admitted the input that will use it.
pub fn configure_embedded_library_fallback_if_needed(needed: bool) {
    if needed {
        library::configure_embedded_library_home_if_unset();
    }
}

/// Select the compact normal renderer for `--no-diagnostics`, not silence diagnostics entirely.
#[must_use]
pub fn diagnostic_mode(no_diagnostics: bool) -> DiagnosticMode {
    if no_diagnostics {
        DiagnosticMode::Normal
    } else {
        DiagnosticMode::Diagnostics
    }
}

/// Report a command whose execution support is absent and terminate with `UNAVAILABLE`.
pub fn exit_runner_feature_unavailable(command: &str) -> ! {
    eprintln!("error: {command} requires the run feature; rebuild with feature `run`");
    exit_status::exit_unavailable();
}

/// Print compiler inspection output and exit with `DATA_ERROR` on failure.
pub fn print_inspection(result: &radix::services::SourceInspection) {
    if !result.text.is_empty() {
        print!("{}", result.text);
    }
    for error in &result.errors {
        eprintln!("{error}");
    }
    if !result.success {
        exit_status::exit_data_error();
    }
}

/// Build single-file compiler config using the default product/manifest locale policy.
#[must_use]
pub fn single_file_locale_config(input: &[String]) -> radix::module::Config {
    single_file_locale_config_and_pack(input, None, None).0
}

/// Build single-file compiler config and optional diagnostic locale pack for an input path or stdin.
#[must_use]
pub fn single_file_locale_config_and_pack(
    input: &[String],
    cli_locale: Option<&str>,
    cli_diagnostics_locale: Option<&str>,
) -> (
    radix::module::Config,
    Option<radix::module::locale::LocalePack>,
) {
    let target = package::product_locale_base().target;
    let result = if input.is_empty() || input[0] == "-" {
        package::no_package_config_with_locale(target, cli_locale, cli_diagnostics_locale)
    } else {
        let path = package::absolutize_path(std::path::Path::new(&input[0]));
        package::config_with_locale(target, &path, cli_locale, cli_diagnostics_locale)
    };
    match result {
        Ok(pair) => pair,
        Err(diagnostic) => {
            let diagnostic = package::attach_path_diagnostic_context(diagnostic);
            eprintln!("{}", radix::module::diagnostics::render_plain(&diagnostic));
            exit_status::exit_for_diagnostic(&diagnostic);
        }
    }
}
