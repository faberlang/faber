//! Thin CLI adapter for `faber lsp` (stdio Language Server Protocol host).
//!
//! Configures `radix_lsp::Server` with the product's embedded reader-locale
//! loader and default diagnostic locale pack, reserves stdout exclusively for
//! framed JSON-RPC traffic, and routes startup/transport failures to stderr.

use super::ir_view::FaberIrViewProvider;
use clap::Args;
use faber_cli::exit_status;
use faber_cli::package;
use radix_lsp::{Server, ServerConfig};
use std::sync::Arc;

/// CLI arguments for `faber lsp`.
#[derive(Args, Debug, Default)]
pub struct LspArgs {
    /// Override the locale pack used to render diagnostic messages (default: `en`).
    #[arg(long, value_name = "LOCALE")]
    pub diagnostics_locale: Option<String>,
}

/// Build the product-configured [`ServerConfig`] for `faber lsp`.
///
/// # Errors
///
/// Returns a configuration diagnostic if the default `en` reader pack or an
/// explicitly requested `--diagnostics-locale` pack cannot be loaded.
pub fn build_server_config(args: &LspArgs) -> Result<ServerConfig, Box<radix::Diagnostic>> {
    faber_cli::library::configure_embedded_library_home_if_unset();
    let default_pack = package::embedded_conversion_locale_pack(package::DEFAULT_CODE_LOCALE)?;
    let mut compiler_config = package::product_locale_base().with_locale_pack(default_pack.clone());
    if compiler_config.library_home.is_none()
        && let Some(home) = faber_cli::library::resolved_library_home()
    {
        compiler_config.library_home = Some(home.path);
    }
    if compiler_config.norma_fallback_home.is_none() {
        compiler_config.norma_fallback_home = radix::program::norma_fallback_library_home_setting();
    }
    let diagnostics_pack = match args.diagnostics_locale.as_deref() {
        Some(locale) => package::embedded_conversion_locale_pack(locale)?,
        None => default_pack,
    };
    let ir_provider = Arc::new(FaberIrViewProvider::new(
        compiler_config.clone(),
        Some(diagnostics_pack.clone()),
    ));
    Ok(ServerConfig {
        compiler_config,
        diagnostics_pack: Some(diagnostics_pack),
        server_version: env!("CARGO_PKG_VERSION").to_owned(),
        discover_workspace_imports: true,
        ir_provider,
    })
}

/// Run the official `faber lsp` server over stdin/stdout.
pub fn cmd_lsp(args: &LspArgs) {
    let config = match build_server_config(args) {
        Ok(config) => config,
        Err(diagnostic) => {
            eprintln!("{}", radix::module::diagnostics::render_plain(&diagnostic));
            exit_status::exit_for_diagnostic(&diagnostic);
        }
    };
    let mut server = Server::new(config);
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    match server.run_stdio(stdin.lock(), stdout.lock()) {
        Ok(0) => {}
        Ok(code) => std::process::exit(code),
        Err(err) => {
            eprintln!("error: faber lsp transport failed: {err}");
            std::process::exit(1);
        }
    }
}
