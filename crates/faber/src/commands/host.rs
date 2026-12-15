//! Render the compiler's static kernel-import manifest for `faber host`.
//!
//! `radix::module::kernel` re-exports the semantic registry and its version. This adapter copies
//! those immutable entries into text or JSON without probing providers or executing host effects.
//! The active registry is empty: `modules: []` or a heading with no rows is complete output, not a
//! load failure. The version is the semantic crate's package version, not a compatibility check.
//!
//! Inputs are parsed subcommand arguments, not source or runtime state. Output goes to stdout;
//! JSON serialization failure prints to stderr and exits with `SOFTWARE`. No files are read or
//! written and no subprocesses are launched. Runtime host construction lives in
//! `faber_cli::package::host_factory`, not in this inspection command.

use clap::Args;
use radix::module::kernel::{KERNEL_MANIFEST_VERSION, kernel_manifest_entries};
use serde::Serialize;

/// Parsed operation for `faber host`; no runtime capability or source input is selected here.
#[derive(Args, Debug)]
pub struct HostArgs {
    /// Parsed inspection operation; clap requires a subcommand rather than a default action.
    #[command(subcommand)]
    pub command: HostCommand,
}

/// Static host metadata views; selecting a view does not establish provider availability.
#[derive(clap::Subcommand, Debug)]
pub enum HostCommand {
    /// List modules and verbs in registry order; an empty registry succeeds with no module rows.
    Manifest(ManifestArgs),
}

/// Output selection for `faber host manifest`; text is the default when `json` is false.
#[derive(Args, Debug)]
pub struct ManifestArgs {
    /// Emit pretty JSON with the registry's version and module array instead of human text.
    #[arg(long)]
    pub json: bool,
}

/// Owned JSON row shape borrowing all names and verb slices from the static registry.
#[derive(Serialize)]
struct ManifestModule {
    /// Canonical kernel module name, distinct from its import spelling.
    name: &'static str,
    /// Authored import coordinate from the registry.
    import_path: &'static str,
    /// Provider coordinate as metadata only; no module is loaded here.
    provider_module: &'static str,
    /// Exact registry spellings; an empty slice serializes as an empty array.
    verbs: &'static [&'static str],
    /// Release label copied verbatim, not parsed or compared as a version.
    since: &'static str,
}

/// Manifest envelope; `version` is supplied by the compiler registry, not computed from row count.
#[derive(Serialize)]
struct HostManifest {
    /// Semantic registry version label, not a schema discriminator computed by this adapter.
    version: &'static str,
    /// Registry order is preserved; empty means there are no active manifest rows.
    modules: Vec<ManifestModule>,
}

/// Dispatch introspection without constructing an execution host or loading a source program.
/// Prints the selected view on stdout; JSON serialization errors terminate with `SOFTWARE`.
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
