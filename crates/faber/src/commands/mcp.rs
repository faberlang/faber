//! Thin CLI adapter for `faber mcp serve` (read-only stdio MCP host).
//!
//! Configures `radix_mcp::Server` with workspace root confinement, the product's
//! embedded reader-locale loader, and read-only host services (`explain`, `doc`,
//! and in-memory `format_source`). Reserves stdout exclusively for newline-delimited
//! JSON-RPC 2.0 MCP traffic and routes startup/transport failures to stderr.

use super::ir_view::FaberIrViewProvider;
use clap::{Args, Subcommand};
use faber_cli::diagnostic_explain;
use faber_cli::exit_status;
use faber_cli::explain::{self, Registry};
use faber_cli::package;
use radix::module::driver::Config;
use radix::module::locale::LocalePack;
use radix_mcp::{
    HostServices, IrViewOutput, IrViewProvider, IrViewRequest, Server, ServerConfig, WorkspaceRoots,
};
use std::path::{Path, PathBuf};

/// Top-level CLI arguments for `faber mcp`.
#[derive(Args, Debug)]
pub struct McpArgs {
    /// MCP server subcommand.
    #[command(subcommand)]
    pub command: McpSubcommand,
}

/// Subcommands under `faber mcp`.
#[derive(Subcommand, Debug)]
pub enum McpSubcommand {
    /// Serve read-only Faber compiler and documentation tools over MCP stdio
    Serve(McpServeArgs),
}

/// CLI arguments for `faber mcp serve`.
#[derive(Args, Debug, Default)]
pub struct McpServeArgs {
    /// Allowed workspace root directory for file-reading tools (repeatable; defaults to cwd).
    #[arg(long, value_name = "DIR")]
    pub root: Vec<PathBuf>,
    /// Override the locale pack used to render diagnostic messages (default: `en`).
    #[arg(long, value_name = "LOCALE")]
    pub diagnostics_locale: Option<String>,
}

/// Product host services backed by `faber`'s embedded docs, explain registry, and formatter.
pub struct FaberHostServices {
    compiler_config: Config,
    diagnostics_locale: Option<String>,
    diagnostics_pack: Option<LocalePack>,
    ir_provider: FaberIrViewProvider,
}

impl FaberHostServices {
    /// Construct host services from the resolved compiler config and diagnostic locale.
    #[must_use]
    pub fn new(
        compiler_config: Config,
        diagnostics_locale: Option<String>,
        diagnostics_pack: Option<LocalePack>,
    ) -> Self {
        let ir_provider =
            FaberIrViewProvider::new(compiler_config.clone(), diagnostics_pack.clone());
        Self {
            compiler_config,
            diagnostics_locale,
            diagnostics_pack,
            ir_provider,
        }
    }
}

impl HostServices for FaberHostServices {
    fn explain(&self, query: &str, locale: Option<&str>) -> Result<String, String> {
        let term = query.trim();
        if term.is_empty() {
            return Err("explain query must not be empty".to_owned());
        }
        if diagnostic_explain::is_diagnostic_query(term) {
            return match diagnostic_explain::lookup_embedded_diagnostic(
                term,
                self.diagnostics_locale.as_deref(),
            ) {
                Ok(Some(explanation)) => Ok(diagnostic_explain::render_plain(&explanation)),
                Ok(None) => Err(format!("no diagnostic explanation found for '{term}'")),
                Err(err) => Err(format!("failed to load diagnostic explanations: {err}")),
            };
        }
        let registry = Registry::load_for_locale(locale)
            .map_err(|err| format!("failed to load embedded explain reference: {err}"))?;
        match registry.render_query(term, false) {
            Ok(Some(output)) => Ok(output),
            Ok(None) => {
                let mut msg = format!("no explanation found for '{term}'");
                if let Some(spelling) = registry.spelling_of_identity(term) {
                    msg.push_str(&format!(
                        " (in this reader locale '{term}' is spelled '{spelling}')"
                    ));
                }
                let hits = registry.search(term);
                if !hits.is_empty() {
                    msg.push_str("\n\n");
                    msg.push_str(&explain::render_search(term, &hits));
                }
                Err(msg)
            }
            Err(err) => Err(format!("explain lookup failed: {err}")),
        }
    }

    fn doc(&self, target: &str, confined_path: Option<&Path>) -> Result<String, String> {
        let input = confined_path.unwrap_or_else(|| Path::new(target));
        super::doc::render_doc_for_mcp(input, &self.compiler_config, self.diagnostics_pack.as_ref())
    }

    fn corpus_search(
        &self,
        query: &str,
        locale: Option<&str>,
    ) -> Result<serde_json::Value, String> {
        let entries = faber_cli::embedded_corpus::search(
            Some(query),
            &faber_cli::embedded_corpus::CorpusFilter::default(),
            locale,
        )?;
        serde_json::to_value(entries)
            .map_err(|err| format!("serialize corpus search results: {err}"))
    }

    fn format_source(&self, name: &str, source: &str) -> Result<String, String> {
        super::format::format_in_memory_for_mcp(name, source, self.diagnostics_pack.as_ref())
    }

    fn emit_ir(&self, request: &IrViewRequest<'_>) -> Result<IrViewOutput, String> {
        self.ir_provider.emit_ir(request)
    }
}

/// Build the product-configured [`ServerConfig`] for `faber mcp serve`.
///
/// # Errors
///
/// Returns an error message if workspace roots cannot be resolved or the
/// requested locale pack cannot be loaded.
pub fn build_server_config(args: &McpServeArgs) -> Result<ServerConfig, String> {
    faber_cli::library::configure_embedded_library_home_if_unset();
    let default_pack = package::embedded_conversion_locale_pack(package::DEFAULT_CODE_LOCALE)
        .map_err(|diag| radix::module::diagnostics::render_plain(&diag))?;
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
        Some(locale) => package::embedded_conversion_locale_pack(locale)
            .map_err(|diag| radix::module::diagnostics::render_plain(&diag))?,
        None => default_pack,
    };
    let root_paths = if args.root.is_empty() {
        vec![
            std::env::current_dir()
                .map_err(|err| format!("failed to determine current working directory: {err}"))?,
        ]
    } else {
        args.root.clone()
    };
    let roots = WorkspaceRoots::new(root_paths)?;
    let host = FaberHostServices::new(
        compiler_config.clone(),
        args.diagnostics_locale.clone(),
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

/// Dispatch `faber mcp` subcommands.
pub fn cmd_mcp(args: &McpArgs) {
    match &args.command {
        McpSubcommand::Serve(serve_args) => cmd_mcp_serve(serve_args),
    }
}

fn cmd_mcp_serve(args: &McpServeArgs) {
    let config = match build_server_config(args) {
        Ok(config) => config,
        Err(err) => {
            eprintln!("error: faber mcp serve failed to initialize: {err}");
            exit_status::exit_usage();
        }
    };
    let mut server = Server::new(config);
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    if let Err(err) = server.run_stdio(stdin.lock(), stdout.lock()) {
        eprintln!("error: faber mcp serve transport failed: {err}");
        std::process::exit(1);
    }
}
