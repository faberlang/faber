//! Render the compiler's static kernel-import manifest for `faber host`.
//!
//! The semantic kernel registry, re-exported by `radix::module::kernel`, owns the entries and
//! version.
//! This module only copies that table into text or JSON for tooling; it does not probe installed
//! providers or execute host operations. The current registry has no kernel modules, so an empty
//! `modules` array (or a text heading with no rows) is a valid, complete result, not a load
//! failure.
//! Output goes to stdout; JSON serialization failure is reported on stderr with a software-error
//! exit. There are no source-file reads, filesystem writes, or subprocesses.

use clap::Args;
use radix::module::kernel::{KERNEL_MANIFEST_VERSION, kernel_manifest_entries};
use serde::Serialize;

/// Arguments for `faber host`.
#[derive(Args, Debug)]
pub struct HostArgs {
    /// Parsed inspection operation; clap requires a subcommand rather than a default action.
    #[command(subcommand)]
    pub command: HostCommand,
}

/// `faber host` subcommands.
#[derive(clap::Subcommand, Debug)]
pub enum HostCommand {
    /// List modules and verbs in registry order; an empty registry succeeds with no module rows.
    Manifest(ManifestArgs),
}

/// Arguments for `faber host manifest`.
#[derive(Args, Debug)]
pub struct ManifestArgs {
    /// Emit pretty JSON with the registry's version and module array instead of human text.
    #[arg(long)]
    pub json: bool,
}

/// Owned JSON row shape borrowing all names and verb slices from the static registry.
#[derive(Serialize)]
struct ManifestModule {
    name: &'static str,
    import_path: &'static str,
    provider_module: &'static str,
    verbs: &'static [&'static str],
    since: &'static str,
}

/// Manifest envelope; `version` is supplied by the compiler registry, not computed from row count.
#[derive(Serialize)]
struct HostManifest {
    version: &'static str,
    modules: Vec<ManifestModule>,
}

/// Dispatch introspection without constructing an execution host or loading a source program.
pub(super) fn cmd_host(command: HostCommand) {
    match command {
        HostCommand::Manifest(args) => cmd_host_manifest(&args),
    }
}

/// Preserve registry order and version on both output surfaces, including an empty module list.
fn cmd_host_manifest(args: &ManifestArgs) {
    let manifest = HostManifest {
        version: KERNEL_MANIFEST_VERSION,
        modules: kernel_manifest_entries()
            .iter()
            .map(|entry| ManifestModule {
                name: entry.module.name(),
                import_path: entry.import_path,
                provider_module: entry.provider_module,
                verbs: entry.verbs,
                since: entry.since,
            })
            .collect(),
    };

    if args.json {
        match serde_json::to_string_pretty(&manifest) {
            Ok(json) => println!("{json}"),
            Err(error) => {
                eprintln!("failed to serialize host manifest: {error}");
                faber_cli::exit_status::exit_software();
            }
        }
        return;
    }

    println!("faber run kernel manifest (v{})", manifest.version);
    for module in &manifest.modules {
        println!("  {}", module.import_path);
        println!("    provider: {}", module.provider_module);
        println!("    since: {}", module.since);
        println!("    verbs: {}", module.verbs.join(", "));
    }
}
