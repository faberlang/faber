//! Product-configured read-only compiler tools for in-process hosts.

use std::path::PathBuf;

use radix_mcp::{ServerConfig, WorkspaceRoots};

use crate::{commands::mcp::FaberHostServices, library, package};

/// Inputs to the product compiler tool factory.
#[derive(Debug, Clone, Default)]
pub struct ServiceOptions {
    /// Allowed workspace directories. An empty list selects the current directory.
    pub roots: Vec<PathBuf>,
    /// Primary provider home. `None` uses the product's ambient resolution policy.
    pub library_home: Option<PathBuf>,
    /// Diagnostic message locale; `None` selects the default.
    pub diagnostics_locale: Option<String>,
}

/// Construct the same configured tools used by the stdio MCP host.
///
/// Installs the embedded standard library and snapshots ambient library settings. This
/// updates process-wide fallback settings; coordinate with other library configuration.
/// An explicit home takes precedence and retains the embedded Norma fallback.
///
/// # Errors
/// Returns an error if a root or locale cannot be resolved.
pub fn build_server_config(options: ServiceOptions) -> Result<ServerConfig, String> {
    library::configure_embedded_library_home_if_unset();
    let default_pack = package::embedded_conversion_locale_pack(package::DEFAULT_CODE_LOCALE)
        .map_err(|diag| radix::module::diagnostics::render_plain(&diag))?;
    let mut compiler_config = package::product_locale_base().with_locale_pack(default_pack.clone());
    if let Some(home) = options.library_home {
        compiler_config.library_home = Some(std::path::absolute(&home).unwrap_or(home));
    } else if compiler_config.library_home.is_none()
        && let Some(home) = library::resolved_library_home()
    {
        compiler_config.library_home = Some(home.path);
    }
    if compiler_config.norma_fallback_home.is_none() {
        compiler_config.norma_fallback_home = radix::program::norma_fallback_library_home_setting();
    }
    let diagnostics_pack = match options.diagnostics_locale.as_deref() {
        Some(locale) => package::embedded_conversion_locale_pack(locale)
            .map_err(|diag| radix::module::diagnostics::render_plain(&diag))?,
        None => default_pack,
    };
    let root_paths = if options.roots.is_empty() {
        vec![
            std::env::current_dir()
                .map_err(|err| format!("failed to determine current working directory: {err}"))?,
        ]
    } else {
        options.roots
    };
    let roots = WorkspaceRoots::new(root_paths)?;
    let host = FaberHostServices::new(
        compiler_config.clone(),
        options.diagnostics_locale,
        Some(diagnostics_pack.clone()),
    );
    Ok(ServerConfig {
        compiler_config,
        diagnostics_pack: Some(diagnostics_pack),
        roots,
        server_version: env!("CARGO_PKG_VERSION").to_owned(),
        host: Box::new(host),
    })
}

#[cfg(test)]
#[path = "mcp_service_test.rs"]
mod tests;
