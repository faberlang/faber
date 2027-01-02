//! CLI adapter for the reusable agent session.

use clap::Args;
#[cfg(not(feature = "agent"))]
use faber_cli::exit_status;
use std::path::PathBuf;

/// CLI arguments for `faber agent`.
#[derive(Args, Debug, Default)]
pub struct AgentArgs {
    /// Allowed workspace root directory for compiler file tools (repeatable; defaults to cwd).
    #[arg(long, value_name = "DIR")]
    pub root: Vec<PathBuf>,
    /// Override the locale pack used to render diagnostic messages.
    #[arg(long, value_name = "LOCALE")]
    pub diagnostics_locale: Option<String>,
    /// Run with the scoped hosted runtime.
    #[arg(long)]
    pub hosted: bool,
    /// Agent argv, passed through verbatim (e.g.
    /// `faber agent --model <model> "prompt"`). Missing
    /// `--gateway`/`--model`/`--api-key` fall back to the
    /// `[agent]` config section (project over user).
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    pub argv: Vec<String>,
}

/// Dispatch `faber agent`.
pub fn cmd_agent(#[cfg_attr(not(feature = "agent"), allow(unused_variables))] args: &AgentArgs) {
    #[cfg(not(feature = "agent"))]
    {
        eprintln!("error: `faber agent` requires the `agent` feature (spike build)");
        exit_status::exit_usage();
    }
    #[cfg(feature = "agent")]
    {
        if args.hosted {
            let prepared = match crate::agent::hosted::prepare_hosted(crate::agent::AgentOptions {
                roots: args.root.clone(),
                library_home: None,
                diagnostics_locale: args.diagnostics_locale.clone(),
                argv: args.argv.clone(),
            }) {
                Ok(prepared) => prepared,
                Err(err) => {
                    eprintln!("error: faber agent failed to initialize: {err}");
                    std::process::exit(1);
                }
            };
            if let Ok(exe) = std::env::current_exe() {
                prepared.register_test_tool(exe.clone());
                prepared.register_run_tool(exe);
            }
            match prepared.run() {
                Ok(output) => {
                    print!("{}", output.session.stdout);
                    eprint!("{}", output.session.stderr);
                    if !output.unconfirmed_children.is_empty()
                        || output.unconfirmed_plugins > 0
                        || output.unconfirmed_http > 0
                        || !output.tasks_confirmed
                    {
                        eprintln!(
                            "warning: hosted shutdown has unconfirmed operations (children: {}, tools: {}, HTTP: {}, tasks confirmed: {})",
                            output.unconfirmed_children.len(),
                            output.unconfirmed_plugins,
                            output.unconfirmed_http,
                            output.tasks_confirmed
                        );
                    }
                    for error in &output.shutdown_errors {
                        eprintln!("warning: hosted shutdown: {error}");
                    }
                    let code = match output.session.result {
                        Ok(code) => i32::try_from(code).unwrap_or(1),
                        Err(error) => {
                            eprintln!("error: hosted agent failed: {error}");
                            1
                        }
                    };
                    std::process::exit(code);
                }
                Err(err) => {
                    eprintln!("error: hosted agent failed: {err}");
                    std::process::exit(1);
                }
            }
        }
        let prepared = match crate::agent::prepare(crate::agent::AgentOptions {
            roots: args.root.clone(),
            library_home: None,
            diagnostics_locale: args.diagnostics_locale.clone(),
            argv: args.argv.clone(),
        }) {
            Ok(prepared) => prepared,
            Err(err) => {
                eprintln!("error: faber agent failed to initialize: {err}");
                std::process::exit(1);
            }
        };
        if let Ok(exe) = std::env::current_exe() {
            prepared.register_test_tool(exe.clone());
            prepared.register_run_tool(exe);
        }
        let installed = match prepared.install() {
            Ok(installed) => installed,
            Err(err) => {
                eprintln!("error: faber agent dispatch install failed: {err}");
                std::process::exit(1);
            }
        };
        if !faber_gen_agent::is_available() {
            eprintln!(
                "note: agent library was built without generated sources; \
                 run `faber emit -t rust --library native/agent` into \
                 target/generated-agent/ and rebuild"
            );
        }
        std::process::exit(installed.run());
    }
}

#[cfg(test)]
#[path = "agent_test.rs"]
mod tests;
