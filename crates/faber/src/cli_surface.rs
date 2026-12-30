//! Shared CLI argument definitions for `faber` and external device-runtime plugins.
//!
//! Keeping these clap argument records in `faber_cli` lets `faber` and `faber-device-runtime`
//! parse every forwarded command (`run`, `test`, `worker`, `debug device-kernels`, `emit`, `build`,
//! `check`, `shell`) with identical flags, aliases, help text, and value validation.

#[path = "cli/emit.rs"]
mod emit;

use clap::{Subcommand, ValueEnum};
use std::path::PathBuf;

use crate::package::DeviceChoice;
pub use crate::target_catalog::FaberCliTarget;
pub use emit::{EmitArgs, KirTargetProfile};

/// Compile-time device admission, independent of runtime backend selection.
///
/// This policy permits analysis to admit variants; it does not prove that a device runtime is
/// present or select where code executes. Clap and `Default` select `Explicit`.
#[derive(
    Debug, Clone, Copy, Default, Eq, PartialEq, ValueEnum, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "kebab-case")]
pub enum DeviceMode {
    /// Admit explicitly annotated device functions; verified local helpers are
    /// admitted too.
    #[default]
    Explicit,
    /// Same admission, and compiled device bodies record this policy.
    Eligible,
}

impl DeviceMode {
    /// Convert admission policy without performing analysis or checking runtime capabilities.
    /// Every CLI variant maps to its compiler counterpart, with no fallback or side effects.
    pub fn to_compiler(self) -> radix::module::driver::DeviceMode {
        match self {
            Self::Explicit => radix::module::driver::DeviceMode::Explicit,
            Self::Eligible => radix::module::driver::DeviceMode::Eligible,
        }
    }
}

/// Shared reader-locale override for source-consuming commands.
///
/// `None` preserves each command's existing source/package defaults; the reader locale and
/// diagnostic message locale remain independent policies.
#[derive(clap::Args, Debug, Default, Clone)]
pub struct SourcePolicyArgs {
    /// Code locale used to read source and select a package-local locale pack.
    #[arg(long = "locale", value_name = "LOCALE")]
    pub locale: Option<String>,
}

/// Shared diagnostic presentation, message-locale, and tri-state diagnostic policy.
#[derive(clap::Args, Debug, Default, Clone)]
pub struct DiagnosticsArgs {
    /// Use compact diagnostics instead of the default message and help
    #[arg(long)]
    pub no_diagnostics: bool,

    /// Message language for diagnostics (independent of code locale).
    #[arg(long = "diagnostics-locale", value_name = "LOCALE")]
    pub diagnostics_locale: Option<String>,

    /// Promote all warning diagnostics to errors (does not promote info advisories)
    #[arg(long)]
    pub deny_warnings: bool,

    /// Promote all deprecation diagnostics (`deprecated` group, including info advisories) to errors
    #[arg(long)]
    pub deny_deprecated: bool,

    /// Suppress non-error diagnostics matching this catalog code or group (repeatable)
    #[arg(long = "allow", value_name = "CODE|GROUP")]
    pub allow: Vec<String>,

    /// Report non-error diagnostics matching this catalog code or group as warnings (repeatable)
    #[arg(long = "warn", value_name = "CODE|GROUP")]
    pub warn: Vec<String>,

    /// Promote non-error diagnostics matching this catalog code or group to errors (repeatable)
    #[arg(long = "deny", value_name = "CODE|GROUP")]
    pub deny: Vec<String>,
}

impl DiagnosticsArgs {
    /// Convert `--no-diagnostics` into the compiler diagnostic rendering mode.
    pub fn diagnostic_mode(&self) -> radix::services::DiagnosticMode {
        if self.no_diagnostics {
            radix::services::DiagnosticMode::Normal
        } else {
            radix::services::DiagnosticMode::Diagnostics
        }
    }

    /// Build the compiler tri-state diagnostic policy from `--allow`, `--warn`, `--deny`,
    /// `--deny-warnings`, and `--deny-deprecated`.
    ///
    /// Rules are ordered by selector specificity (`all` -> narrow groups -> specific codes)
    /// so targeted code rules override broader group flags regardless of flag placement.
    pub fn diagnostic_policy(&self) -> radix::module::driver::DiagnosticPolicy {
        let mut rules = Vec::with_capacity(self.allow.len() + self.warn.len() + self.deny.len());
        for selector in &self.allow {
            rules.push(radix::module::driver::DiagnosticRule::allow(selector));
        }
        for selector in &self.warn {
            rules.push(radix::module::driver::DiagnosticRule::warn(selector));
        }
        for selector in &self.deny {
            rules.push(radix::module::driver::DiagnosticRule::deny(selector));
        }
        rules.sort_by_key(|rule| rule.selector.specificity());
        radix::module::driver::DiagnosticPolicy {
            deny_warnings: self.deny_warnings,
            deny_deprecated: self.deny_deprecated,
            rules,
            cap: None,
        }
    }
}

/// Native routine provider selection.
#[derive(Debug, Clone, Copy, Eq, PartialEq, ValueEnum)]
pub enum Providers {
    /// Allow native routines when supported.
    Auto,
    /// Use KIR implementations only.
    None,
}

impl Providers {
    pub fn choice(self) -> crate::package::ProvidersChoice {
        match self {
            Self::Auto => crate::package::ProvidersChoice::Auto,
            Self::None => crate::package::ProvidersChoice::None,
        }
    }
}

/// Shared kernel admission and lowering policy (`--device-mode`, `--safe`, `--deterministic`).
#[derive(clap::Args, Debug, Default, Clone)]
pub struct KernelPolicyArgs {
    /// Device admission policy applied while compiling source.
    #[arg(long, value_enum, default_value = "explicit")]
    pub device_mode: DeviceMode,

    /// Run every kernel at the default tier, whatever its `@ kernel relaxed`
    /// or `@ kernel unsafe` annotation says. It can only lower a tier. Use it
    /// to check whether a relaxed or unsafe kernel changes answers, and for
    /// release or verification builds. `[device] safe = true` in `faber.toml`
    /// sets it for the package; no environment variable does.
    #[arg(long)]
    pub safe: bool,

    /// Request deterministic floating-point evaluation in lowered kernels,
    /// forbidding contraction and reduction reordering. `[device] deterministic = true`
    /// in `faber.toml` sets it for the package.
    #[arg(long)]
    pub deterministic: bool,

    /// Select native routine providers; overrides [device] providers.
    #[arg(long, value_enum)]
    pub providers: Option<Providers>,
}

impl KernelPolicyArgs {
    /// Apply CLI and manifest kernel lowering policy to a compiler configuration.
    pub fn apply_to_config(
        &self,
        config: radix::module::driver::Config,
        input_path: &std::path::Path,
    ) -> radix::module::driver::Config {
        let mut config = config.with_device_mode(self.device_mode.to_compiler());
        config.providers_none =
            crate::package::resolve_providers(self.providers.map(Providers::choice), input_path)
                == crate::package::ProvidersChoice::None;
        let config = if crate::package::resolve_safe_kernels(self.safe, input_path) {
            config.with_safe_kernels()
        } else {
            config
        };
        if crate::package::resolve_deterministic_kernels(self.deterministic, input_path) {
            config.with_deterministic_kernels()
        } else {
            config
        }
    }
}

/// Mutually exclusive package-vs-single-file routing overrides.
///
/// When neither flag is set, each command retains its automatic path-based routing default.
#[derive(clap::Args, Debug, Default, Clone, Copy, Eq, PartialEq)]
pub struct PackageRoutingArgs {
    /// Force package routing mode
    #[arg(long, conflicts_with = "no_package")]
    pub package: bool,

    /// Force single-file mode without package discovery
    #[arg(long = "no-package", conflicts_with = "package")]
    pub no_package: bool,
}

/// Library home selection shared by commands that resolve provider checkouts.
#[derive(clap::Args, Debug, Default, Clone)]
pub struct LibraryHomeArgs {
    /// Directory holding provider checkouts such as `<DIR>/gradus/src`. `Some` overrides the
    /// nearest manifest's `[paths] library_home`; `None` leaves manifest/embedded policy in place.
    /// This is the provider-parent directory, not one library's source root; no path is checked
    /// by clap.
    #[arg(long = "library-home", value_name = "DIR")]
    pub library_home: Option<PathBuf>,
}

/// Arguments for `faber debug`, a group of low-level developer commands.
#[derive(clap::Args, Debug)]
pub struct DebugArgs {
    /// Selected developer command.
    #[command(subcommand)]
    pub command: DebugCommand,
}

/// Low-level compiler inspection and ABI output commands.
#[derive(Subcommand, Debug)]
pub enum DebugCommand {
    /// Tokenize source and output JSON
    Lex(InputArgs),
    /// Parse source and output a syntax summary or the full AST as JSON
    Parse(ParseInputArgs),
    /// Inspect HIR from source or a loaded artifact
    ///
    /// Source output is a canonical S-expression with `hir-fhir`, otherwise JSON.
    /// `--load` outputs JSON and requires `hir-fhir`.
    Hir(HirInputArgs),
    /// Inspect exact, symbolic or deferred space member counts
    Spaces(SpaceInspectArgs),
    /// Lower checked HIR to AIR primal graphs and synthesized backward companions
    Air(AirInputArgs),
    /// Lower checked HIR to a canonical MIR S-expression section
    Mir(MirInputArgs),
    /// Validate and output normalized CLI IR as JSON
    #[command(name = "cli-ir")]
    CliIr(InputArgs),
    /// Print the host ABI contract emitted by this Faber compiler
    Abi(AbiArgs),
    /// Dump device KIR and target text
    DeviceKernels(DeviceKernelsArgs),
}

/// Device compiler inspection; never opens a runtime or executes user code.
#[derive(clap::Args, Debug)]
pub struct DeviceKernelsArgs {
    /// Source file or package to inspect (default: current directory).
    #[arg(default_value = ".", value_name = "PATH")]
    pub input: PathBuf,
}

/// Parsed `debug abi` command payload.
#[derive(clap::Args, Debug)]
pub struct AbiArgs {
    /// Output format for the ABI contract.
    #[arg(short = 'f', long = "format", value_enum, default_value_t = AbiFormat::Json)]
    pub format: AbiFormat,

    /// Optional output path. When omitted, writes to stdout.
    #[arg(short = 'o', long = "output")]
    pub output: Option<PathBuf>,
}

/// ABI artifact format selected by `faber debug abi --format`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
pub enum AbiFormat {
    /// Canonical pretty JSON with a computed fingerprint.
    #[default]
    Json,
    /// Runtime-facing Rust constants artifact.
    Rust,
}

/// Single-file or stdin inspection inputs.
#[derive(clap::Args, Debug)]
pub struct InputArgs {
    /// Input file path, or `-` to read one source document from stdin
    #[arg(required = true, value_name = "PATH")]
    pub input: Vec<String>,
}

/// Parse-only inspection of one file or stdin.
#[derive(clap::Args, Debug)]
pub struct ParseInputArgs {
    /// Include the recursive syntax tree with resolved symbol text in the JSON ast field.
    #[arg(long)]
    pub full: bool,

    /// Input file path, or `-` to read one source document from stdin
    #[arg(required = true, value_name = "PATH")]
    pub input: Vec<String>,
}

/// Source or analyzed-artifact input grammar for `faber debug hir`.
#[derive(clap::Args, Debug)]
pub struct HirInputArgs {
    /// Load analyzed HIR from an IR-only `.fab` document with `+++ sexp hir`.
    /// `None` selects source inspection.
    #[arg(long, value_name = "FILE")]
    pub load: Option<PathBuf>,

    /// Input file path, or `-` to read one source document from stdin
    #[arg(required_unless_present = "load", value_name = "PATH")]
    pub input: Vec<String>,
}

/// Inspect declarations in one checked source file or stdin.
#[derive(clap::Args, Debug)]
pub struct SpaceInspectArgs {
    /// Source file path, or `-` for stdin.
    pub input: String,
    /// Request numeric materialization within the compiler's count budget.
    #[arg(long)]
    pub numeric: bool,
}

/// Source inspection inputs and library lookup override for AIR dumps.
#[derive(clap::Args, Debug)]
pub struct AirInputArgs {
    #[command(flatten)]
    pub input: InputArgs,
    #[command(flatten)]
    pub library: LibraryHomeArgs,
}

/// Source inspection inputs and library lookup override for MIR documents.
#[derive(clap::Args, Debug)]
pub struct MirInputArgs {
    #[command(flatten)]
    pub input: InputArgs,
    #[command(flatten)]
    pub library: LibraryHomeArgs,
}

/// Build request for a file or package; `package::cmd_build` owns output writing and tool runs.
#[derive(clap::Args, Debug)]
pub struct BuildArgs {
    /// Shared kernel admission and lowering policy.
    #[command(flatten)]
    pub kernel: KernelPolicyArgs,

    /// Shared diagnostic presentation, locale, and warning-promotion policy.
    #[command(flatten)]
    pub diagnostics: DiagnosticsArgs,

    /// Output target; `None` uses the manifest's target when declared, otherwise `clif` (a native executable, no Rust toolchain).
    /// This selection does not establish backend availability.
    #[arg(short = 't', long = "target")]
    pub target: Option<String>,

    /// Output directory for build artifacts; when supplied for a package Rust build, the final
    /// artifact is copied here while generated sources remain with the package. A package `clif`
    /// build without this flag links under the package's `target/faber/clif`.
    #[arg(short = 'o', long = "out-dir")]
    pub out_dir: Option<PathBuf>,

    /// Package vs single-file routing override; neither flag keeps automatic detection.
    #[command(flatten)]
    pub routing: PackageRoutingArgs,

    /// Build release profile instead of debug
    #[arg(long)]
    pub release: bool,

    /// Worker count baked into emitted host targets. With no explicit value,
    /// `[device] threads` is used when configured; otherwise the generated
    /// program chooses half of the available cores at runtime (minimum one).
    #[arg(long = "threads", value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    pub threads: Option<u32>,

    /// Run the target language's formatter on the emitted code before writing files
    #[arg(long)]
    pub format: bool,

    /// Run a linter and auto-fix issues where possible before writing files.
    /// This is independent of --format; use both flags if you want formatting + linting.
    #[arg(long)]
    pub linter: bool,

    /// Disable reading from or writing to the local IR/output cache for this invocation.
    #[arg(long = "no-ir-cache")]
    pub no_ir_cache: bool,

    /// Include co-located `+++ faber test` sections and standalone `*.proba` suites when the
    /// selected external emitter plugin advertises `test_emission` support.
    #[arg(long = "with-tests")]
    pub with_tests: bool,

    /// Opt in to experimental BFAB v1 binary HIR package transport for external emitter plugins.
    #[arg(long = "experimental-bfab")]
    pub experimental_bfab: bool,

    /// Linker executable override for native `clif` / `isa` builds; overrides `[target.clif] linker` in `faber.toml`.
    #[arg(long = "linker", value_name = "PATH")]
    pub linker: Option<PathBuf>,

    /// Reader locale policy; `None` retains manifest and product defaults.
    #[command(flatten)]
    pub source: SourcePolicyArgs,

    /// Input file or package path (default: current directory)
    #[arg(default_value = ".", value_name = "PATH")]
    pub input: String,

    /// Library-home override for import resolution (`LibraryHomeArgs`);
    /// `None` defers to the manifest `[paths] library_home` and then the
    /// embedded home
    #[command(flatten)]
    pub library: LibraryHomeArgs,
}

/// Semantic check request with optional target, MIR-lowering, or advisory reporting work.
///
/// Clap makes AIR and device reports exclusive, requires a report for JSON, and rejects selected
/// incompatible modes. Dispatch still validates input shape and warning codes; path-dependent
/// reports and target checks cannot use stdin. Reports are advice, not execution results, and
/// target-specific checks may compile internally while discarding output.
#[derive(clap::Args, Debug)]
#[command(group(clap::ArgGroup::new("check_report").args(["air", "check_device"]).multiple(false)))]
pub struct CheckArgs {
    /// Shared kernel admission and lowering policy.
    #[command(flatten)]
    pub kernel: KernelPolicyArgs,

    /// Shared diagnostic presentation, locale, and warning-promotion policy.
    #[command(flatten)]
    pub diagnostics: DiagnosticsArgs,

    /// Reader locale policy; `None` retains manifest and product defaults.
    #[command(flatten)]
    pub source: SourcePolicyArgs,

    /// Override the Faber language edition for this check (`balbus` or `hyginus`);
    /// overrides file frontmatter and `[package] edition` in `faber.toml`
    #[arg(long = "edition", value_name = "EDITION")]
    pub edition: Option<String>,

    /// Downgrade unresolved/import-driven semantic errors to warnings
    #[arg(long)]
    pub permissive: bool,

    /// Per-function cognitive complexity budget for this check (0 disables
    /// W0046); overrides the baked-in default for this run
    #[arg(long = "complexity-budget", value_name = "N")]
    pub complexity_budget: Option<u32>,

    /// Per-function cognitive complexity budget for `@ kernel` functions in
    /// this check (0 disables W0046 for kernels); advisory-only (never gates
    /// kernel admission); overrides the baked-in kernel default for this run
    #[arg(long = "kernel-complexity-budget", value_name = "N")]
    pub kernel_complexity_budget: Option<u32>,

    /// Print an advisory AIR-lane compatibility report (report-only); rows
    /// carry the census tier labels ADMISSIBLE-KERNEL, ADMISSIBLE-ONE-AWAY,
    /// WOULD-REJECT, and NOT-A-TARGET
    #[arg(long)]
    pub air: bool,

    /// Emit the selected AIR or device report as versioned JSON Lines.
    #[arg(long, requires = "check_report")]
    pub json: bool,

    /// Also compile the program to Faber's reference form without running
    /// it; reports errors semantic analysis cannot see (a program that
    /// checks but cannot run). Needs a file or package path
    #[arg(long, conflicts_with_all = ["air", "permissive"])]
    pub lower: bool,

    /// Report stored eligibility for every callable and advise where the
    /// package's kernels run serialized on this device
    /// (`cpu`, `metal`, `cuda` or `amd`): a single-lane kernel, a kernel the device
    /// runs as one sequential call, a kernel it cannot place, and with
    /// `--partitions` a kernel that will not split across the partitions.
    /// With `--device cuda --partitions N` (N above 1) it also prints the
    /// planner audit: each kernel whose cross-partition syncs are avoidable,
    /// and why. The rows are `info` advice (INFO001), never errors; the package is
    /// lowered and its device image built as `faber run --device` builds it,
    /// and nothing runs. Needs a file or package path
    #[arg(
        long = "device",
        id = "check_device",
        value_enum,
        value_name = "DEVICE",
        conflicts_with_all = ["air", "permissive"]
    )]
    pub device: Option<DeviceChoice>,

    /// With `--device`: the partition count of the one spanned logical
    /// device to advise for (default 1), as
    /// `faber run --partitions N`
    #[arg(
        long = "partitions",
        value_name = "N",
        requires = "check_device",
        value_parser = clap::value_parser!(u32).range(1..)
    )]
    pub partitions: Option<u32>,

    /// Independently verify a dual `.fab` file's cached `+++ sexp hir` section
    /// against fresh source analysis and exact canonical serialization (read-only).
    #[arg(
        long = "verify-hir",
        conflicts_with_all = ["air", "lower", "check_device", "target", "permissive"]
    )]
    pub verify_hir: bool,

    /// Package vs single-file routing override; neither flag keeps automatic detection.
    #[command(flatten)]
    pub routing: PackageRoutingArgs,

    /// Disable reading from or writing to the local IR cache for this invocation.
    #[arg(long = "no-ir-cache")]
    pub no_ir_cache: bool,

    /// Compilation target to check against: reports the refusals a build or
    /// emit for this target would give, writing nothing. Without it, a
    /// package manifest's declared `[build] target` is checked when present.
    /// Needs a file or package path, not stdin
    #[arg(short = 't', long = "target", value_enum, conflicts_with_all = ["air"])]
    pub target: Option<FaberCliTarget>,

    /// Input file or package path (default: current directory), or `-` for stdin
    #[arg(default_value = ".", value_name = "PATH")]
    pub input: Vec<String>,

    /// Library-home override for import resolution (`LibraryHomeArgs`);
    /// `None` defers to the manifest `[paths] library_home` and then the
    /// embedded home
    #[command(flatten)]
    pub library: LibraryHomeArgs,
}

/// Engines `faber run --target` selects. Most build the package for a
/// compiled target and run the result; the retired `runner` spelling is kept
/// hidden only so dispatch can provide migration guidance.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum RunTarget {
    /// Retired spelling retained only to provide a clear migration error.
    #[value(name = "interpreter", hide = true)]
    Interpreter,
    /// Build and run using the external Go emitter.
    #[value(name = "go")]
    Go,
    /// Build and run using the external Swift emitter.
    #[value(name = "swift")]
    Swift,
    /// Build and run the package as a Python program.
    #[value(name = "python")]
    Python,
    /// Emit a relocatable native object via the external ISA plugin, link it
    /// against `runtime/clif`, and run the resulting executable.
    #[value(name = "isa")]
    Isa,
    /// Compile the package to native code in memory (Cranelift JIT) and run it
    /// in this process: no object file, no linker, nothing else installed.
    #[value(name = "clif-jit")]
    ClifJit,
}

/// Execution request for a source file, package, or ZIP archive.
#[derive(clap::Args, Debug)]
pub struct RunArgs {
    /// Explicit worker placement file (JSON/TOML) or `env` for dynamic ephemeral mTLS rendezvous
    #[arg(long, value_name = "TOPOLOGY")]
    pub cluster: Option<PathBuf>,

    /// File containing the shared cluster bootstrap secret required by `--cluster env`
    #[arg(long, value_name = "FILE")]
    pub token_file: Option<PathBuf>,

    /// Override the number of local partitions/GPUs hosted by Node 0 when using `--cluster env`
    #[arg(long, value_name = "COUNT")]
    pub local_partitions: Option<u32>,

    /// Startup deadline in milliseconds to wait for remote workers during `--cluster env` rendezvous
    #[arg(long, value_name = "MS")]
    pub join_timeout_ms: Option<u64>,

    /// Optional per-partition memory budget override in bytes for `--cluster env`
    #[arg(long, value_name = "BYTES")]
    pub partition_budget_bytes: Option<u64>,

    /// Optional port to bind Node 0's co-located worker listener under `--cluster env`
    #[arg(long, value_name = "PORT")]
    pub worker_port: Option<u16>,

    /// Optional routable advertise address (`<ip:port>` or `<ip>`) for Node 0's worker under `--cluster env`
    #[arg(long, value_name = "ADDR")]
    pub advertise_addr: Option<String>,

    /// Internal worker device override for `--cluster env` testing (for example `fake-cuda`)
    #[arg(long, hide = true, value_name = "DEVICE")]
    pub cluster_device: Option<String>,

    /// Explicit N-dimensional device mesh shape for hierarchical `--cluster env` runs
    /// (for example `32x64x8`, `16x16x256`, or `2x2x2x2`; rank >= 3 admits recursive controllers)
    #[arg(long = "cluster-mesh", value_name = "SHAPE")]
    pub cluster_mesh: Option<String>,

    /// Shared kernel admission and lowering policy.
    #[command(flatten)]
    pub kernel: KernelPolicyArgs,

    /// Shared diagnostic presentation, locale, and warning-promotion policy.
    #[command(flatten)]
    pub diagnostics: DiagnosticsArgs,

    /// Path to run (defaults to current directory)
    #[arg(default_value = ".", value_name = "PATH")]
    pub path: PathBuf,

    /// Package vs single-file routing override; neither flag keeps automatic detection.
    #[command(flatten)]
    pub routing: PackageRoutingArgs,

    /// Library-home override for import resolution (`LibraryHomeArgs`);
    /// `None` defers to the manifest `[paths] library_home` and then the
    /// embedded home
    #[command(flatten)]
    pub library: LibraryHomeArgs,

    /// Explicit execution engine; `None` runs on the Cranelift JIT, refusing (never interpreting) a
    /// program it declines. The MIR interpreter is unavailable.
    #[arg(long = "target", short = 't', value_enum, value_name = "TARGET")]
    pub target: Option<RunTarget>,

    /// Reader and diagnostic locale policy; `None` retains manifest and product defaults.
    #[command(flatten)]
    pub source: SourcePolicyArgs,

    /// Device selection for programs with kernels: `cpu` (default), `metal`, `cuda`, `amd`, or `interpreter`.
    #[arg(long = "device", value_enum, value_name = "DEVICE")]
    pub device: Option<DeviceChoice>,

    /// Worker count for the `cpu` device, or the emitted host target selected by `--target`.
    #[arg(long = "threads", value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    pub threads: Option<u32>,

    /// Virtual partition count for the `cpu`, `metal` or `cuda` device (default 1).
    #[arg(long = "partitions", value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    pub partitions: Option<u32>,

    /// Request the host/device streaming chunk size, in bytes.
    /// `[device] stream_chunk_bytes` in `faber.toml` sets it for the package; no environment variable does.
    #[arg(long = "stream-chunk-bytes", value_name = "BYTES")]
    pub stream_chunk_bytes: Option<u64>,

    /// Emit diagnostic runner statistics after a package run.
    #[arg(long)]
    pub stats: bool,

    /// Write diagnostic runner statistics to a JSON file.
    #[arg(long = "stats-file", value_name = "PATH")]
    pub stats_file: Option<PathBuf>,

    /// Seed for the runner's map/set iteration-order shuffle; 0 turns it off;
    /// default is a random seed per run. This interpreter-only option is unavailable.
    #[arg(long = "shuffle-seed", value_name = "N")]
    pub shuffle_seed: Option<u64>,

    /// Print developer diagnostics on stderr (device driver counters); never
    /// changes program output
    #[arg(long)]
    pub debug: bool,

    /// Disable reading from or writing to the local IR cache for this invocation.
    #[arg(long = "no-ir-cache")]
    pub no_ir_cache: bool,

    /// Arguments passed to the interpreted program (after --)
    #[arg(allow_hyphen_values = true, last = true)]
    pub args: Vec<String>,
}

impl RunArgs {
    /// Both statistics sinks (`--stats` and `--stats-file`) select the same measured run route.
    pub fn requests_run_stats(&self) -> bool {
        self.stats || self.stats_file.is_some()
    }
}

/// Raw argument vector for `faber shell` (and the `fsh` multi-call symlink).
#[derive(clap::Args, Debug)]
pub struct ShellArgs {
    /// Raw shell options, source selector, and trailing script arguments.
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    pub raw: Vec<std::ffi::OsString>,
}

/// Membership and transport configuration for the device worker command.
#[derive(clap::Args, Debug)]
#[command(group(
    clap::ArgGroup::new("worker_mode")
        .required(true)
        .args(["config", "join"])
))]
pub struct WorkerArgs {
    /// Static worker membership, device budgets and mutual TLS identity file
    #[arg(long, value_name = "FILE", conflicts_with = "join")]
    pub config: Option<PathBuf>,

    /// Coordinator rendezvous address (`<host:port>`) for ephemeral mTLS cluster join
    #[arg(long, value_name = "HOST:PORT", conflicts_with = "config")]
    pub join: Option<String>,

    /// Device backend hosted by this worker when using `--join` (`cuda`, `metal`, `cpu`, `fake-cuda`)
    #[arg(long, value_name = "DEVICE", requires = "join")]
    pub device: Option<String>,

    /// Optional worker listen address (`<ip:port>` or `<ip>`) when using `--join`
    #[arg(long, value_name = "ADDR", requires = "join")]
    pub bind: Option<String>,

    /// File containing the shared cluster bootstrap secret required by `--join`
    #[arg(long, value_name = "FILE", requires = "join")]
    pub token_file: Option<PathBuf>,

    /// Override the number of local partitions/GPUs hosted by this worker
    #[arg(long, value_name = "COUNT", requires = "join")]
    pub local_partitions: Option<u32>,

    /// Startup deadline in milliseconds for rendezvous connection and assignment
    #[arg(long, value_name = "MS", requires = "join")]
    pub join_timeout_ms: Option<u64>,

    /// Optional per-partition memory budget override in bytes when using `--join`
    #[arg(long, value_name = "BYTES", requires = "join")]
    pub partition_budget_bytes: Option<u64>,
}

/// Configuration for a recursive sub-cluster controller daemon (`faber controller`).
#[derive(clap::Args, Debug)]
pub struct ControllerArgs {
    /// Parent coordinator or parent controller rendezvous address (`<host:port>`)
    #[arg(long, value_name = "HOST:PORT")]
    pub join: String,

    /// Local rendezvous listen address (`<ip:port>`) where child workers or sub-controllers join
    #[arg(long, value_name = "HOST:PORT")]
    pub listen: String,

    /// Inner device mesh slice owned by this controller (for example `64x8` or `2x2x2`)
    #[arg(long = "mesh-slice", value_name = "SHAPE")]
    pub mesh_slice: String,

    /// Device backend hosted by leaf workers under this controller (`cuda`, `metal`, `fake-cuda`)
    #[arg(long, value_name = "DEVICE")]
    pub device: Option<String>,

    /// Optional parent/peer-facing listen address (`<ip:port>` or `<ip>`)
    #[arg(long, value_name = "ADDR")]
    pub bind: Option<String>,

    /// File containing the shared cluster bootstrap secret
    #[arg(long, value_name = "FILE")]
    pub token_file: Option<PathBuf>,

    /// Optional explicit outer coordinate rank (`0..parent_axis_size - 1`)
    #[arg(long, value_name = "RANK")]
    pub rank: Option<u32>,

    /// Startup deadline in milliseconds for child rendezvous and parent join
    #[arg(long, value_name = "MS")]
    pub join_timeout_ms: Option<u64>,
}

/// Arguments for `faber test`, whose handler runs each selected case on the Cranelift JIT.
#[derive(clap::Args, Debug)]
pub struct TestArgs {
    /// Shared kernel admission and lowering policy.
    #[command(flatten)]
    pub kernel: KernelPolicyArgs,

    /// Shared diagnostic presentation, locale, and warning-promotion policy.
    #[command(flatten)]
    pub diagnostics: DiagnosticsArgs,

    /// Package path or single `.fab` / `.proba` file to test
    #[arg(default_value = ".", value_name = "PATH")]
    pub path: PathBuf,

    /// Library-home override for import resolution (`LibraryHomeArgs`);
    /// `None` defers to the manifest `[paths] library_home` and then the
    /// embedded home
    #[command(flatten)]
    pub library: LibraryHomeArgs,

    /// Reader and diagnostic locale policy; `None` retains manifest and product defaults.
    #[command(flatten)]
    pub source: SourcePolicyArgs,

    /// Device selection. Every case runs on the Cranelift JIT, in its own
    /// process. Defaults to `cpu`, which dispatches kernels through a CPU
    /// device session, as `faber run --device cpu` does. `interpreter` and
    /// GPU devices are refused before a test runs; `--list` executes nothing
    /// and needs no device.
    #[arg(long = "device", value_enum, value_name = "DEVICE")]
    pub device: Option<DeviceChoice>,

    /// Worker count for the `cpu` device, as for `faber run`. Precedence:
    /// `--threads` > manifest `[device] threads` > half the available cores,
    /// minimum one. Results are identical at any worker count. Valid only
    /// with `--device cpu`.
    #[arg(long = "threads", value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    pub threads: Option<u32>,

    /// Logical partition count for the `cpu` device (default 1). Valid only with `--device cpu`.
    #[arg(long = "partitions", value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    pub partitions: Option<u32>,

    /// Environment name that `only_in` modifiers match, in addition to the
    /// OS name.
    #[arg(long = "only-in", value_name = "NAME")]
    pub only_in: Option<String>,

    /// Reject every `only` (`solum`) test instead of letting it focus the run,
    /// so a focused test can never hide the others; the rest still run.
    /// `faber corpus` passes it for committed cases.
    #[arg(long = "forbid-only")]
    pub forbid_only: bool,

    /// Repeatable substring filter on case path (`suite/name`) or title.
    /// Matching filters are combined with OR. File-scoped filters use
    /// `path.proba::name`.
    #[arg(long = "filter", value_name = "FILTER")]
    pub filter_flag: Vec<String>,

    /// Positional harness filter (same meaning as one `--filter`)
    #[arg(value_name = "FILTER")]
    pub filter: Option<String>,

    /// Repeatable negated filter. Matching cases are excluded after filters.
    #[arg(long = "skip", value_name = "FILTER")]
    pub skip: Vec<String>,

    /// Load only `*.proba` sources matching this path pattern (repeatable).
    /// Patterns are relative to the package source root (`*` wildcards allowed).
    /// Bare stems match `name.proba` (e.g. `--include math`).
    #[arg(long = "include", value_name = "PATTERN")]
    pub include: Vec<String>,

    /// Skip `*.proba` sources matching this path pattern (repeatable).
    #[arg(long = "exclude", value_name = "PATTERN")]
    pub exclude: Vec<String>,

    /// Select tests by source-level test name
    #[arg(long)]
    pub name: Option<String>,

    /// Select tests by source-level suite path, joined with `/`.
    /// Repeatable values are combined with OR.
    #[arg(long, value_name = "SUITE")]
    pub suite: Vec<String>,

    /// Select tests by source-level tag modifier. Repeatable values are
    /// combined with OR.
    #[arg(long, value_name = "TAG")]
    pub tag: Vec<String>,

    /// List selected cases without executing them
    #[arg(long)]
    pub list: bool,

    /// Emit machine-readable JSON report on stdout instead of human-readable text
    #[arg(long)]
    pub json: bool,

    /// Stop after the first failed or blocked case
    #[arg(long = "fail-fast")]
    pub fail_fast: bool,

    /// Select only cases marked with the source-level `only` focus modifier
    #[arg(long)]
    pub focused: bool,

    /// Require the filter to match the full case path or title exactly
    #[arg(long)]
    pub exact: bool,

    /// Show test output (do not capture stdout/stderr from test bodies)
    #[arg(long)]
    pub nocapture: bool,

    /// Include selection-filtered cases as skips in the report
    #[arg(long)]
    pub include_ignored: bool,

    /// Package vs single-file routing override; neither flag keeps automatic detection.
    #[command(flatten)]
    pub routing: PackageRoutingArgs,

    /// Disable reading from or writing to the local IR cache for this invocation.
    #[arg(long = "no-ir-cache")]
    pub no_ir_cache: bool,

    /// Exit 0 when no cases are discovered or matched after filtering
    #[arg(long = "allow-no-tests")]
    pub allow_no_tests: bool,

    /// Wall-clock timeout (seconds) applied to every test case that has no
    /// per-test `temporis` modifier; an overrun case is killed. 0 is rejected
    /// fail-closed.
    #[arg(long = "test-timeout", value_name = "SECONDS", value_parser = parse_test_timeout_secs)]
    pub test_timeout: Option<u64>,

    /// Maximum number of test cases to execute concurrently in forked child
    /// processes. Defaults to a bounded core-aware count (`min(4, max(1, cpus / 2))`);
    /// pass `-j 1` for strict serial execution or a higher count to scale up.
    /// 0 is rejected fail-closed.
    #[arg(short = 'j', long = "jobs", value_name = "N", value_parser = parse_test_jobs)]
    pub jobs: Option<usize>,
}

/// Parse whole positive seconds for `--test-timeout`, with no I/O or duration conversion.
fn parse_test_timeout_secs(value: &str) -> Result<u64, String> {
    let parsed: u64 = value
        .parse()
        .map_err(|_| format!("invalid --test-timeout seconds: {value}"))?;
    if parsed == 0 {
        Err("--test-timeout requires a positive number of seconds".to_owned())
    } else {
        Ok(parsed)
    }
}

/// Parse a whole positive concurrency limit for `--jobs` / `-j`, rejecting zero fail-closed.
fn parse_test_jobs(value: &str) -> Result<usize, String> {
    let parsed: usize = value
        .parse()
        .map_err(|_| format!("invalid --jobs count: {value}"))?;
    if parsed == 0 {
        Err("--jobs requires a positive worker count".to_owned())
    } else {
        Ok(parsed)
    }
}

/// Out-of-place IR cache projection and standalone artifact export commands (`J2`/`J3`).
#[derive(clap::Args, Debug)]
pub struct IrArgs {
    /// Selected IR export/strip command.
    #[command(subcommand)]
    pub command: IrCommand,
}

/// Out-of-place IR projection and standalone export subcommands.
#[derive(Subcommand, Debug)]
pub enum IrCommand {
    /// Export a dual authored+IR `.fab` document strictly out of place
    #[command(name = "export-dual")]
    ExportDual(IrExportDualArgs),
    /// Strip cached IR sections from a dual `.fab` document strictly out of place
    #[command(name = "strip-dual")]
    StripDual(IrStripDualArgs),
    /// Export a strict standalone complete-carriage HIR `.fab` document from package cache state
    #[command(name = "export-standalone")]
    ExportStandalone(IrExportStandaloneArgs),
}

/// Artifact tier selector accepted by `faber ir export-standalone` for explicit refusal reporting.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
pub enum IrExportTier {
    /// Portable HIR section (`+++ sexp hir`).
    #[default]
    Hir,
    /// Internal-only `iface` tier (explicitly refused).
    Iface,
    /// AIR tier (explicitly refused on package standalone export).
    Air,
    /// MIR tier (explicitly refused on package standalone export).
    Mir,
    /// KIR tier (explicitly refused on package standalone export).
    Kir,
    /// LIR tier (explicitly refused on package standalone export).
    Lir,
}

/// Route selector accepted by `faber ir export-standalone` for explicit refusal reporting.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
pub enum IrExportRoute {
    /// Rehydrate validated transitive providers from a package cache record into standalone HIR.
    #[default]
    #[value(name = "package-cache-hir")]
    PackageCacheHir,
    /// Package-cache MIR standalone export (explicitly refused).
    #[value(name = "package-cache-mir")]
    PackageCacheMir,
    /// Package-cache AIR standalone export (explicitly refused).
    #[value(name = "package-cache-air")]
    PackageCacheAir,
    /// Package-cache LIR standalone export (explicitly refused).
    #[value(name = "package-cache-lir")]
    PackageCacheLir,
    /// Package-cache KIR standalone export (explicitly refused).
    #[value(name = "package-cache-kir")]
    PackageCacheKir,
    /// Internal `iface` tier export (explicitly refused).
    #[value(name = "package-cache-iface")]
    PackageCacheIface,
    /// Renaming a reduced package document as standalone (explicitly refused).
    #[value(name = "reduced-package-rename")]
    ReducedPackageRename,
}

/// Arguments for `faber ir export-dual`.
#[derive(clap::Args, Debug)]
pub struct IrExportDualArgs {
    /// Authored `.fab` source file (never modified in place).
    #[arg(value_name = "SOURCE")]
    pub input: PathBuf,

    /// Separate out-of-place destination path for the dual `.fab` document.
    #[arg(short = 'o', long = "output", value_name = "OUTPUT")]
    pub output: PathBuf,

    /// Optional pre-existing IR-only `.fab` document or raw canonical HIR S-expression file.
    /// When omitted, neutral `IncludeCarried` HIR is analyzed from `SOURCE` without modifying it.
    #[arg(long = "from-ir", value_name = "PATH")]
    pub from_ir: Option<PathBuf>,

    /// Optional output path for the JSON `ReversalMetadata` sidecar needed by `strip-dual`.
    #[arg(long = "reversal", value_name = "PATH")]
    pub reversal: Option<PathBuf>,

    /// Allow replacing an existing `+++ sexp hir` section while retaining exact replaced bytes.
    #[arg(long = "replace-existing")]
    pub replace_existing: bool,

    /// Explicitly opt in to stripping a terminal `+++ signature` trailer and emitting an unsigned
    /// separate out-of-place copy. Default policy refuses signed inputs. Signatures are never
    /// carried onto modified bytes.
    #[arg(long = "allow-unsigned-copy")]
    pub allow_unsigned_copy: bool,

    /// Retain a full verbatim snapshot of the original bytes in reversal metadata instead of
    /// minimal patch records.
    #[arg(long = "full-original")]
    pub full_original: bool,

    /// Optional language edition override (`balbus` or `hyginus`).
    #[arg(long = "edition", value_name = "EDITION")]
    pub edition: Option<String>,

    /// Reader locale policy override.
    #[command(flatten)]
    pub source: SourcePolicyArgs,

    /// Library-home override for import resolution.
    #[command(flatten)]
    pub library: LibraryHomeArgs,
}

/// Arguments for `faber ir strip-dual`.
#[derive(clap::Args, Debug)]
pub struct IrStripDualArgs {
    /// Dual `.fab` document containing cached IR sections (never modified in place).
    #[arg(value_name = "DUAL")]
    pub input: PathBuf,

    /// Separate out-of-place destination path for the restored original bytes.
    #[arg(short = 'o', long = "output", value_name = "OUTPUT")]
    pub output: PathBuf,

    /// Path to the JSON `ReversalMetadata` sidecar produced by `faber ir export-dual --reversal`.
    /// Omitting this fails closed because exact original bytes cannot be proved without metadata.
    #[arg(long = "reversal", value_name = "PATH")]
    pub reversal: Option<PathBuf>,
}

/// Arguments for `faber ir export-standalone`.
#[derive(clap::Args, Debug)]
pub struct IrExportStandaloneArgs {
    /// Package directory, `faber.toml`, or entry `.fab` file whose v1 IR cache store will be read.
    #[arg(value_name = "PACKAGE")]
    pub input: PathBuf,

    /// Separate out-of-place destination path for the standalone IR-only HIR `.fab` artifact.
    #[arg(short = 'o', long = "output", value_name = "OUTPUT")]
    pub output: PathBuf,

    /// Normalized package-relative source path of the root module to export
    /// (defaults to the cached package's entry module).
    #[arg(long = "root", value_name = "SOURCE_PATH")]
    pub root: Option<String>,

    /// Edition written into the emitted `+++ toml` header
    /// (defaults to the cached package's recorded edition).
    #[arg(long = "edition", value_name = "EDITION")]
    pub edition: Option<String>,

    /// Artifact tier to export (only `hir` is supported; others fail closed explicitly).
    #[arg(long = "tier", value_enum, default_value_t = IrExportTier::Hir)]
    pub tier: IrExportTier,

    /// Export route to validate (only `package-cache-hir` is supported; others fail closed explicitly).
    #[arg(long = "route", value_enum, default_value_t = IrExportRoute::PackageCacheHir)]
    pub route: IrExportRoute,

    /// Library-home override for resolving external providers.
    #[command(flatten)]
    pub library: LibraryHomeArgs,
}
