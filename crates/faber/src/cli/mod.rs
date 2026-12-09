//! Argument grammar and pre-dispatch library-policy probes for the `faber` binary.
//!
//! `Cli` accepts either command-string evaluation or a `Command` payload; per-command records
//! carry input spellings, policy flags, and requested sinks, not compiler source/arena state.
//! `commands/mod.rs` converts them into service requests and owns feature gates, routing,
//! diagnostics, process exits, and all execution. Heavy command help stays beside its argument
//! schema so the flag grammar and user explanation have one owner.
//!
//! Clap enforces the declared enums, numeric ranges, requirements, and mode exclusions. It does
//! not establish path existence, target availability, locale validity, or semantic correctness.
//! Direct Rust construction bypasses clap validation, so callers must preserve those relations.
//! Unless a field says otherwise, `None` means no explicit override and an empty repeated option
//! means no selections; the consuming command owns any fallback. Source-input vectors used by
//! single-input handlers take their first element; they are not implicit batch requests.
//!
//! Argument construction has no I/O. `Command::library_home_inputs` only clones policy inputs,
//! but `Command::installs_embedded_library_fallback` can read a build manifest to predict routing.
//! That probe suppresses read errors because the build command diagnoses them later. Neither
//! method changes the shared home: dispatch applies configuration and may materialize the embedded
//! library before calling a handler. Compiler phase order and HIR/MIR invariants remain with the
//! module/program APIs, not this parser.

mod emit;

use clap::{Parser, Subcommand, ValueEnum};
/// Emission payload defined in `cli/emit.rs`; target spellings are shared with the product library.
pub use emit::EmitArgs;
#[cfg(test)]
pub use emit::KirTargetProfile;
use faber_cli::package::DeviceChoice;
pub use faber_cli::target_catalog::FaberCliTarget;
use std::path::PathBuf;

/// Compile-time device admission, independent of runtime backend selection.
///
/// This policy permits analysis to admit variants; it does not prove that a device runtime is
/// present or select where code executes. Clap and `Default` select `Explicit`.
#[derive(Debug, Clone, Copy, Default, Eq, PartialEq, ValueEnum, serde::Deserialize)]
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

/// Shared long-help epilogue embedded at compile time, not loaded from the installed filesystem.
const FABER_AFTER_HELP: &str = include_str!("../../help/faber-after-help.md");

/// Long help for check input routing and target-aware refusal policy.
const CHECK_LONG_ABOUT: &str = "\
Run semantic analysis on a file or package.

`faber check` owns package checking, including auto-detected packages.
`radix check` is single-file compiler-dev checks.

Package directories and faber.toml inputs use package mode. A directory
without a faber.toml manifest is treated as a legacy package whose entry is
<main.fab>; named libraries without that manifest use `faber library check`
instead.

Library resolution: --library-home (or `[paths] library_home` in faber.toml)
is searched first. For `norma:*` imports, the embedded Norma is used when that
home has no `norma/` checkout. `faber doctor` prints the resolved home and
per-library availability.

Availability taxonomy: `norma` is the builtin identity row (LibraryProvider::Builtin);
other provider names are package identity. On disk a checkout is a faber
package (faber.toml), a cista source package (cista.toml / src fallback), or
not found. Identity always follows the import specifier, never the manifest.

Packages that pin locale = \"la\" parse on the Latin keyword surface. English
sources in those packages fail until the pin matches the source locale.

`--target T` checks against compilation target T with the same refusal logic
`faber build --target T` uses: what passes here cannot be refused later by a
build for the same target. Without the flag, a package whose manifest declares
`[build] target` is checked against that target (a library's declaration
governs its analysis lane only, never an artifact build of the library); with
neither, check runs semantic analysis only.
";

/// Long help for complete-unit formatting, locale preservation, and optional wrapping.
const FORMAT_LONG_ABOUT: &str = "\
Format complete Faber source units through the canonical HIR re-emitter. Each
file selects its source reader locale independently: frontmatter, then the
package manifest, then the product default en. Reading from stdin (`-`) has no
package context and therefore uses en when it has no frontmatter locale. Format
preserves the frontmatter metadata and does not translate between reader locales.
For source conversion use `faber convert --to <LOCALE>`. A local declaration must
be inside a complete function or `main` unit; format does not accept fragments.
Does not write unless `--write` is given: the default reports each file that
would change and exits 1 when any would.

Output is not wrapped: canonical lines keep no width limit. `--width N` (or the
package manifest key `[format] width = N`) opts in to wrapping lines wider than
N display columns, indentation included. `--width` wins over the manifest key,
and with neither set nothing wraps. Wrapping only moves existing token
boundaries onto a new line; it never splits a token, string or comment, and
never breaks where a newline changes meaning (annotation sugar, schema
columns, the `if` of a guarded `throw`/`panic`, the `from` of copy-with-changes, a
`return` value, `write` and extraction lists). An unbreakable span wider than N
overflows. Reading from stdin (`-`) has no package, so only the flag applies.

Library resolution: a library package's own `<provider>:*` imports resolve from
its source root directly. External provider imports search `--library-home`
first, else each file's nearest manifest `[paths] library_home`, with embedded
Norma as fallback for `norma:*`.
";

/// Long help distinguishing reader-locale conversion from same-locale formatting.
const CONVERT_LONG_ABOUT: &str = "\
Convert complete Faber source units between reader-locale surfaces. --from
forces the source reader pack for every selected file; without it, each file
uses frontmatter, then its package manifest, then the product default en. --to
is one command-wide target pack. Successful output replaces or inserts
frontmatter `locale = \"<target>\"` while preserving unrelated metadata. Use a
wrapper such as `main { let list<u32> values ← empty }` when probing a
local declaration; fragments are not accepted. `--stdout` and `-` (stdin) emit
one complete converted document. Does not write unless `--write` is given: the
default (spelled `--check`) reports files that would change and exits 1 if any
would.
";

/// Long help for provider-home interface checking, distinct from application checking.
const CHECK_LIBRARY_LONG_ABOUT: &str = "\
Check a named library's complete interface graph from the library home.

v1 resolves <name> from the configured library home (`--library-home` or
[paths] library_home). For Norma only, the embedded copy is a fallback when
that home has no `norma/` checkout; other names are not resolved from it. The
source root mirrors the import resolver: top-level faber.toml if present,
otherwise
<home>/<name>/src. v1 does not parse
cista.toml, does not discover CISTAE_HOME or faber.lock store roots, and
does not replace `scripta/check-source` or run .proba tests.

Identity is the import specifier (`norma` stays builtin). This command
does not classify a library as Package from manifest metadata and is not
an alias for application `faber check`.
";

/// Long help for the manifest-backed target-binding verifier's accepted input shape.
const VERIFY_LIBRARY_LONG_ABOUT: &str = "\
Verify a library package's target binding manifest.

Requires a faber.toml manifest at the library root. Pass the package
directory or that faber.toml path. A directory without faber.toml fails
when reading the sought <root>/faber.toml.
";

/// Long help for static MIR cost classes; these are classifications, not timings.
const COST_LONG_ABOUT: &str = "\
Report static runtime-cost classes over a package's lowered MIR.

`faber cost` classifies conversion sites and uncosted extern calls as
relative classes (C0 register op, C1 scan/format, C2 allocate+copy, C3
walk+transform), plus foldable (F) and uncosted (U) buckets. It does not
measure wall time. Cost units are relative classes, not time.

The same package discovery front half as `faber check` compiles to
ValidatedMir and stops before emit. Default output includes C0 sites.
`--min-class C1` hides cheaper C-class sites; F and U buckets stay
visible. `--json` emits the same records as a versioned machine contract.
";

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
    pub fn choice(self) -> faber_cli::package::ProvidersChoice {
        match self {
            Self::Auto => faber_cli::package::ProvidersChoice::Auto,
            Self::None => faber_cli::package::ProvidersChoice::None,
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
        config.providers_none = faber_cli::package::resolve_providers(
            self.providers.map(Providers::choice),
            input_path,
        ) == faber_cli::package::ProvidersChoice::None;
        let config = if faber_cli::package::resolve_safe_kernels(self.safe, input_path) {
            config.with_safe_kernels()
        } else {
            config
        };
        if faber_cli::package::resolve_deterministic_kernels(self.deterministic, input_path) {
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

/// Grouped root help template organizing visible subcommands into logical sections.
const ROOT_HELP_TEMPLATE: &str = "\
{before-help}{about-with-newline}
{usage-heading} {usage}

New to Faber? LLM agents, run these before writing code:
  faber skill read faber                Core syntax, bindings, functions, operators, traps
  faber skill read faber-types          Classes, enums, unions, records, optionals, matching
  faber skill read faber-collections    Strings, chars, lists, maps, sets, ranges, indexing
  faber skill read faber-packages       faber.toml, imports, main args, tests, native builds
  faber skill read faber-errors         Error channels (`⇥`), do/catch, `⊥` defaults, panic
  faber skill read faber-norma          Standard-library quick start (`norma:*` modules)
  faber skill read faber-kernels        Shaped compute kernels (`@kernel`, CPU / GPU devices)
  faber skill read canonical-faber      Idiomatic Faber style and review checklist
  faber doc norma                       List stdlib modules (`faber doc norma:<module>` for APIs)
  faber explain <term|type|glyph|code>  Keywords, built-in type methods, glyphs, diagnostics
  faber corpus search <words...>        Verified runnable examples (`corpus show <id>`)

Package & Execution:
  init       Create a new Faber package
  check      Run semantic analysis on a file or package
  build      Compile a file or package and write output to disk
  run        Run Faber source (single file, package, or archive)
  shell      Run Faber scripts and inline snippets (`fsh`, `fsh -c`, `fsh -e`)
  test       Run test cases on the Cranelift JIT (no Cargo / rustc on the package)
  repl       Interactive runner REPL (source builds with feature `interpreter` only)

Source & Reference:
  format     Format Faber source (HIR re-emit at the source's own locale)
  convert    Convert source between reader-locale surfaces
  emit       Compile to target for stdout
  doc        Render exported declarations with their signatures and doc comments
  explain    Explain a Faber glyph, keyword, or grammar term
  skill      List, read, or install embedded skills
  cost       Report static runtime-cost classes over lowered MIR

Library & Verification:
  library    Check or verify Faber libraries (`check`, `verify`)
  corpus     Verify a corpus case or suite against the sections in its input files
  perf       Run performance benchmarks on a corpus suite, scenario directory, or .fab file
  targets    Show supported targets and current capability notes

Toolchain & Runtime:
  doctor     Show resolved library home, probing provenance, and availability
  host       Script host introspection (kernel manifest)
  model      Inspect model file metadata (safetensors)
  worker     Execute prepared device entries as a worker
  update     Check for or install a newer released faber
  versions   List installed faber versions and the active one
  uninstall  Remove installed faber versions (product files only)

{options}{after-help}";

// Root parser for the `faber` binary; parsing does not dispatch a command.
//
// Root arguments conflict with subcommands. Clap still permits neither form, so the dispatcher
// rejects a request with both `eval_source` and `command` absent. Help and version are handled by
// the CLI exit adapter before command dispatch.
#[derive(Parser, Debug)]
#[command(
    name = "faber",
    bin_name = "faber",
    about = "Faber project and package tool",
    long_about = "Faber project and package tool.\n\nBuild, check, test, format, and run Faber packages and single-file programs.",
    help_template = ROOT_HELP_TEMPLATE,
    after_long_help = FABER_AFTER_HELP,
    args_conflicts_with_subcommands = true,
    version
)]
pub struct Cli {
    /// Inline Faber source for interpreted evaluation; `None` selects subcommand dispatch.
    /// An empty supplied string is still a command-string request, not missing input.
    #[arg(short = 'c', long = "command")]
    pub eval_source: Option<String>,

    /// Device for command-string evaluation. Command strings run only on the MIR interpreter,
    /// so `interpreter` is required; anything else is refused (`ENGINE001`). Only a source
    /// build with cargo feature `interpreter` compiles that runner in: official release
    /// binaries omit it, and `fsh -c` / `fsh -e` run snippets on the Cranelift JIT instead.
    #[arg(long, value_enum, value_name = "DEVICE", requires = "eval_source")]
    pub device: Option<DeviceChoice>,

    /// Program arguments after `--` for command-string evaluation, excluding the separator.
    /// Empty means no program arguments; hyphen-prefixed values are preserved.
    #[arg(last = true, allow_hyphen_values = true, hide = true)]
    pub eval_args: Vec<String>,

    /// Selected subcommand. `None` with no `-c`/`--command` source is a
    /// usage error the dispatcher refuses; `--command` runs without one.
    #[command(subcommand)]
    pub command: Option<Command>,
}

/// User-facing requests consumed by the command dispatcher.
///
/// Each payload preserves parsed options, not compiler analysis. A parseable variant does not
/// prove its optional feature or target is compiled in. Inspection aliases are distinct from
/// compilation: in particular `Hir` requests lowering, not full semantic typechecking.
#[derive(Subcommand, Debug)]
pub enum Command {
    /// Compile a file or package and write output to disk
    #[command(override_usage = "faber build [OPTIONS] [PATH]")]
    Build(BuildArgs),

    /// Verify a corpus case or suite against the sections in its input files
    Corpus(CorpusArgs),

    /// Run performance benchmarks on a corpus suite, scenario directory, or .fab file
    Perf(PerfArgs),

    /// List, read, or install embedded skills
    #[command(alias = "skills")]
    Skill(crate::commands::skills::SkillArgs),

    /// Show supported targets and current capability notes
    Targets,

    /// Run semantic analysis on a file or package
    #[command(long_about = CHECK_LONG_ABOUT)]
    Check(CheckArgs),

    /// Check or verify Faber libraries
    Library(LibraryArgs),

    /// Lift foreign source to Faber source using an installed lifter
    Lift(faber_cli::lift::LiftArgs),

    /// Show resolved library home, probing provenance, and availability
    Doctor(DoctorArgs),

    /// Check for or install a newer released faber (or `--edge` rolling build)
    Update(crate::commands::update::UpdateArgs),

    /// Remove installed faber versions (product files only)
    Uninstall(crate::commands::update::UninstallArgs),

    /// List installed faber versions and the active one
    Versions(crate::commands::update::VersionsArgs),

    /// Report static runtime-cost classes over lowered MIR
    #[command(long_about = COST_LONG_ABOUT)]
    Cost(CostArgs),

    /// Create a new Faber package
    Init(InitArgs),

    /// Explain a Faber glyph, keyword, or grammar term
    Explain(ExplainArgs),

    /// Run Faber source (single file, package, or archive)
    Run(RunArgs),

    /// Run Faber scripts and inline snippets (`fsh` entry point)
    #[command(disable_help_flag = true, disable_version_flag = true)]
    Shell(ShellArgs),

    /// Execute prepared device entries as a worker using an explicit membership configuration
    Worker(WorkerArgs),

    /// Interactive runner REPL (accumulating cells, re-lowers each line)
    #[command(
        long_about = "Interactive runner REPL (accumulating cells, re-lowers each line).\n\n\
Runs only on the MIR interpreter, which a source build compiles in with cargo\n\
feature `interpreter`; official release binaries omit that runner and refuse the\n\
command (exit 69, `ENGINE001`). On a release binary, `fsh -c` / `fsh -e` run\n\
snippets on the Cranelift JIT."
    )]
    Repl(ReplArgs),

    /// Run test cases on the Cranelift JIT (no Cargo / rustc on the package)
    Test(TestArgs),

    /// Hidden compiler and runtime inspection commands.
    #[command(hide = true)]
    Debug(DebugArgs),

    /// Compile to target for stdout (compatibility alias for `radix emit`)
    Emit(EmitArgs),

    /// Format Faber source (HIR re-emit at the source's own locale)
    #[command(long_about = FORMAT_LONG_ABOUT)]
    Format(FormatArgs),

    /// Render exported declarations with their signatures and doc comments
    /// (plain text, or a stable machine-readable surface with --json)
    Doc(DocArgs),

    /// Convert source between reader-locale surfaces (en, la, zh-Hans, …) —
    /// HIR-backed round-trip; not a formatter; report-only unless `--write`
    /// is given (see `faber convert --help`)
    #[command(long_about = CONVERT_LONG_ABOUT)]
    Convert(ConvertArgs),

    /// Migrate Faber source across deprecations and editions (report-only by
    /// default; use `--write` to apply verified rewrites)
    Migrate(MigrateArgs),

    /// Script host introspection (kernel manifest)
    Host(crate::commands::host::HostArgs),

    /// Inspect model file metadata (safetensors)
    Model(ModelArgs),
}

impl Command {
    /// Return owned `(flag, probe)` inputs for ambient library-home configuration.
    ///
    /// The first option is the explicit override, if this command carries one. The second is
    /// a path whose nearest manifest may supply `[paths] library_home`; source vectors contribute
    /// only their first element. `None` is not proof that no manifest policy applies: the library
    /// configuration consumer uses the current directory when no probe is supplied. This method
    /// performs no lookup or shared-state mutation.
    pub fn library_home_inputs(&self) -> (Option<PathBuf>, Option<PathBuf>) {
        match self {
            Self::Build(args) => (
                args.library.library_home.clone(),
                Some(PathBuf::from(&args.input)),
            ),
            Self::Perf(args) => (args.library.library_home.clone(), args.directory.clone()),
            Self::Check(args) => (
                args.library.library_home.clone(),
                args.input
                    .first()
                    .filter(|s| s.as_str() != "-")
                    .map(PathBuf::from),
            ),
            Self::Emit(args) => (
                args.library.library_home.clone(),
                args.input
                    .first()
                    .filter(|s| s.as_str() != "-")
                    .map(PathBuf::from),
            ),
            Self::Run(args) => (args.library.library_home.clone(), Some(args.path.clone())),
            Self::Test(args) => (args.library.library_home.clone(), Some(args.path.clone())),
            Self::Format(args) => (
                args.library.library_home.clone(),
                args.paths
                    .first()
                    .filter(|p| p.as_path() != std::path::Path::new("-"))
                    .cloned(),
            ),
            Self::Doc(args) => (args.library.library_home.clone(), Some(args.input.clone())),
            Self::Cost(args) => (
                args.library.library_home.clone(),
                args.input
                    .first()
                    .filter(|s| s.as_str() != "-")
                    .map(PathBuf::from),
            ),
            Self::Debug(DebugArgs {
                command: DebugCommand::Mir(args),
            }) => (
                args.library.library_home.clone(),
                args.input
                    .input
                    .first()
                    .filter(|s| s.as_str() != "-")
                    .map(PathBuf::from),
            ),
            Self::Corpus(args) => {
                let run = args.run_args();
                (run.library.library_home.clone(), run.input.clone())
            }
            Self::Convert(args) => (
                args.library.library_home.clone(),
                args.paths
                    .first()
                    .filter(|p| p.as_path() != std::path::Path::new("-"))
                    .cloned(),
            ),
            Self::Library(LibraryArgs {
                command: LibraryCommand::Check(args),
            }) => (args.library.library_home.clone(), None),
            Self::Doctor(args) => (args.library.library_home.clone(), None),
            _ => (None, None),
        }
    }

    /// Whether dispatch should install embedded Norma into an otherwise unset shared home.
    ///
    /// Standalone module-resolver routes need that setting on an installed binary; package
    /// routes can obtain embedded fallback through their own resolver. Check and emit use the
    /// standalone resolver; `build` predicts its single-file route from target policy. This can
    /// read the manifest, suppressing errors that the real build later reports. Other variants
    /// use only their flags; this method itself never installs or materializes anything.
    ///
    /// `doctor` and `library check` deliberately return false: they resolve provenance directly,
    /// and pre-installing fallback would make an embedded home appear configured. True only
    /// requests an installation attempt; existing configuration and materialization failure are
    /// handled by `configure_embedded_library_home_if_unset` in the product library.
    #[cfg(test)]
    pub fn installs_embedded_library_fallback(&self) -> bool {
        match self {
            Self::Check(args) => args.air || args.input.first().is_some_and(|input| input == "-"),
            Self::Emit(_)
            | Self::Format(_)
            | Self::Convert(_)
            | Self::Shell(_)
            | Self::Test(_)
            | Self::Corpus(_) => true,
            Self::Build(args) => build_installs_embedded_library_fallback(args),
            _ => false,
        }
    }
}

/// Whether `faber build` runs its input through a single-file lane that needs the standalone
/// resolver's embedded-home setting. Package routes use their package resolver's own fallback.
#[cfg(test)]
pub(crate) fn build_installs_embedded_library_fallback(args: &BuildArgs) -> bool {
    build_runs_a_single_file_lane(args)
}

/// Whether `faber build` runs its input through a single-file lane: the
/// target/input routing `package::use_package_compiler` sends anywhere but
/// the package loader. Those lanes resolve imports through the standalone
/// module resolver and need the embedded home on a released binary; the
/// package-routed lanes resolve through the package loader, which falls back
/// to the embedded home itself.
///
/// The target is what `cmd_build` resolves: the explicit `--target` flag,
/// else the manifest's declared `[build] target`, else the Cranelift (`clif`) default. A manifest
/// that cannot be read here is resolved again (and reported) by the command
/// itself; this predicate only decides the fallback, so it treats the error
/// as "no manifest target".
#[cfg(test)]
fn build_runs_a_single_file_lane(args: &BuildArgs) -> bool {
    let path = std::path::Path::new(&args.input);
    let target = match args.target.as_deref() {
        Some(target) => {
            use clap::ValueEnum;
            let Ok(target) = FaberCliTarget::from_str(target, true) else {
                return true;
            };
            target.to_radix()
        }
        None => faber_cli::package::manifest_declared_build_target(path)
            .ok()
            .flatten()
            // The same default `faber build` applies when no target is named.
            .unwrap_or_else(|| FaberCliTarget::MirClif.to_radix()),
    };
    !faber_cli::package::use_package_compiler(target, path, args.routing.package)
        || args.routing.no_package
}

/// Arguments for `faber debug`, a hidden group of low-level developer commands.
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
    /// Parse source and output AST as JSON
    Parse(InputArgs),
    /// Lower AST to HIR and output as JSON
    Hir(HirInputArgs),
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

/// Arguments for `faber doctor`.
#[derive(clap::Args, Debug, Default)]
pub struct DoctorArgs {
    /// Library-home override for import resolution (`LibraryHomeArgs`);
    /// `None` has doctor report the ambient resolution as it stands
    #[command(flatten)]
    pub library: LibraryHomeArgs,
}

/// Arguments for `faber doc`.
#[derive(clap::Args, Debug)]
pub struct DocArgs {
    /// A `.fab` file, package directory / `faber.toml`, `norma` (module index),
    /// or `norma:<module>` (module API). Use `faber doc norma` for the index
    /// and `faber doc norma:<module>` for an API, e.g. `faber doc norma:fs`
    /// (default: current directory)
    #[arg(default_value = ".", value_name = "PATH")]
    pub input: PathBuf,

    /// Emit one versioned JSON document instead of plain text
    #[arg(long)]
    pub json: bool,

    /// Shared diagnostic presentation, locale, and warning-promotion policy.
    #[command(flatten)]
    pub diagnostics: DiagnosticsArgs,

    /// Reader locale policy; `None` retains source defaults.
    #[command(flatten)]
    pub source: SourcePolicyArgs,

    /// Library-home override for import resolution (`LibraryHomeArgs`).
    #[command(flatten)]
    pub library: LibraryHomeArgs,
}

/// Same-locale complete-unit formatting and output-mode selection.
///
/// Clap excludes incompatible modes and zero widths; without a mode flag the handler reports
/// drift. File discovery, reader policy, parsing, re-emission, and any writes happen in
/// `commands/format.rs`, not while constructing this request.
#[derive(clap::Args, Debug)]
pub struct FormatArgs {
    /// Shared diagnostic presentation, locale, and warning-promotion policy.
    #[command(flatten)]
    pub diagnostics: DiagnosticsArgs,

    /// Files or directories to format (default: current package directory), or `-`
    /// to read one source document from stdin and print the formatted result to stdout.
    ///
    /// Each root resolves the package that contains it (nearest faber.toml,
    /// walking up).
    #[arg(value_name = "PATH")]
    pub paths: Vec<PathBuf>,

    /// Library-home override for import resolution (`LibraryHomeArgs`);
    /// `None` defers to each file's nearest manifest `[paths] library_home`
    /// and then the embedded home
    #[command(flatten)]
    pub library: LibraryHomeArgs,

    /// Report files that would change without writing (the default; explicit
    /// spelling); exit 1 if any file would change
    #[arg(long, conflicts_with_all = ["write", "stdout"])]
    pub check: bool,

    /// Write formatted output to stdout instead of reporting (exactly one
    /// input file)
    #[arg(long, conflicts_with_all = ["check", "write"])]
    pub stdout: bool,

    /// Write formatted source back to the file (default is report-only)
    #[arg(long, conflicts_with_all = ["check", "stdout"])]
    pub write: bool,

    /// Wrap lines wider than N display columns (indentation included) at
    /// legal token boundaries. Wins over the manifest `[format] width`; with
    /// neither set output is not wrapped. A token or protected span wider
    /// than N overflows rather than breaking
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    pub width: Option<u32>,
}

/// Complete-unit reader-locale conversion and output-mode selection.
///
/// The target locale string is required syntactically but loaded by the handler. Report-only is
/// the default; clap excludes conflicting modes, and the handler checks the resolved file count
/// before stdout output. Reader-pack validity is checked during pack loading, not argument parsing.
#[derive(clap::Args, Debug)]
pub struct ConvertArgs {
    /// Shared diagnostic presentation, locale, and warning-promotion policy.
    #[command(flatten)]
    pub diagnostics: DiagnosticsArgs,

    /// Files or directories to convert (default: current directory), or `-`
    /// to read one source document from stdin and print the converted result to stdout
    #[arg(value_name = "PATH")]
    pub paths: Vec<PathBuf>,

    /// Library-home override for import resolution; `None` defers to each input's manifest.
    #[command(flatten)]
    pub library: LibraryHomeArgs,

    /// Target reader locale (required; e.g. en, la, zh-Hans). One target pack
    /// is used for every selected complete source file.
    #[arg(long = "to", value_name = "LOCALE")]
    pub to: String,

    /// Force the source reader locale for every selected file. Without this,
    /// each file uses frontmatter, package manifest, then product default en.
    #[arg(long = "from", value_name = "LOCALE")]
    pub from: Option<String>,

    /// Report files that would change without writing (the default; explicit
    /// spelling); exit 1 if any file would change
    #[arg(long, conflicts_with_all = ["write", "stdout"])]
    pub check: bool,

    /// Write converted output to stdout instead of reporting (exactly one
    /// input file)
    #[arg(long, conflicts_with_all = ["check", "write"])]
    pub stdout: bool,

    /// Write converted source back to the file (default is report-only)
    #[arg(long, conflicts_with_all = ["check", "stdout"])]
    pub write: bool,
}

/// Source migration selection and output mode (`faber migrate`).
///
/// Report-only by default (exits 1 on drift), matching `faber format` and `faber convert`.
/// `--list` prints registered migrations and exits 0 without reading source files.
#[derive(clap::Args, Debug)]
pub struct MigrateArgs {
    /// Files or directories to migrate (default: current directory)
    #[arg(value_name = "PATH")]
    pub paths: Vec<PathBuf>,

    /// Library-home override for import resolution; `None` defers to each input's manifest.
    #[command(flatten)]
    pub library: LibraryHomeArgs,

    /// List registered migrations, execution tiers, and target editions, then exit 0
    #[arg(long, conflicts_with_all = ["id", "to_edition", "check", "stdout", "write"])]
    pub list: bool,

    /// Run one named migration (see `faber migrate --list`)
    #[arg(long, value_name = "MIGRATION", conflicts_with = "to_edition")]
    pub id: Option<String>,

    /// Run all migrations required to reach the target edition and verify under that edition
    #[arg(long = "to-edition", value_name = "EDITION", conflicts_with = "id")]
    pub to_edition: Option<String>,

    /// Report files that would change without writing (the default; explicit spelling);
    /// exit 1 if any file would change
    #[arg(long, conflicts_with_all = ["write", "stdout"])]
    pub check: bool,

    /// Write migrated output to stdout instead of reporting (exactly one input file)
    #[arg(long, conflicts_with_all = ["check", "write"])]
    pub stdout: bool,

    /// Write verified migrated source back to changed files (default is report-only)
    #[arg(long, conflicts_with_all = ["check", "stdout"])]
    pub write: bool,
}

/// File/package build policy and output destination.
///
/// The handler resolves the effective target from the flag, manifest, or Cranelift default, checks
/// compiled-in support, and selects a package or single-file route. Artifact writing, optional
/// formatter/linter calls, and any target toolchain processes belong to that route. None occurs
/// during parsing; `package` requests routing rather than certifying a valid package.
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

/// Performance scenario runner request. The command owns manifest discovery and execution; clap
/// validates only the selected size/repetition values, not the manifest or package paths.
#[derive(clap::Args, Debug)]
pub struct PerfArgs {
    /// Scenario directory, corpus suite directory, or single `.fab` file (required unless `--compare` or `--report` is used)
    #[arg(value_name = "PATH", required_unless_present_any = ["compare", "report"])]
    pub directory: Option<PathBuf>,

    /// Library-home override for package compilation; `None` defers to each package manifest.
    #[command(flatten)]
    pub library: LibraryHomeArgs,

    /// Named size from each selected scenario's manifest
    #[arg(long, default_value = "medium")]
    pub size: String,

    /// Run only a variant with this manifest name
    #[arg(long)]
    pub variant: Option<String>,

    /// Override each manifest's repetition count
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    pub reps: Option<u32>,

    /// Override warmup count for target benchmark runs
    #[arg(long)]
    pub warmup: Option<u32>,

    /// Targets to benchmark on a corpus suite or `.fab` file (comma list)
    #[arg(long, value_name = "TARGET,...", value_delimiter = ',')]
    pub targets: Vec<String>,

    /// CPU worker counts for the `clif-jit` thread axis on target benchmark runs (comma list)
    #[arg(long, value_name = "N,...", value_delimiter = ',')]
    pub threads: Vec<u32>,

    /// Filter target benchmark suite cases by domain (comma list)
    #[arg(long, value_name = "DOMAIN,...", value_delimiter = ',')]
    pub domain: Vec<String>,

    /// Filter target benchmark suite cases by category (comma list)
    #[arg(long, value_name = "CATEGORY,...", value_delimiter = ',')]
    pub category: Vec<String>,

    /// Filter target benchmark suite cases by exact case id (comma list)
    #[arg(long = "case", value_name = "ID,...", value_delimiter = ',')]
    pub case: Vec<String>,

    /// Refuse the run above this 1-minute load average
    #[arg(long)]
    pub max_load: Option<f64>,

    /// Declared host label; preflight every scenario against it before running: AC power, load
    /// within --max-load, a release compiler, a clean tree, and Metal availability for any
    /// selected device=metal variant. Any failure writes one `not-attempted` row per selected
    /// scenario to --json, names the first failing cause, and exits nonzero
    #[arg(long, value_name = "LABEL", conflicts_with_all = ["compare", "report"])]
    pub require_host: Option<String>,

    /// Render a gap report from receipt JSONL files instead of running scenarios
    #[arg(
        long,
        value_name = "FILES...",
        num_args = 1..,
        conflicts_with_all = ["directory", "compare", "require_host"]
    )]
    pub report: Vec<PathBuf>,

    /// Write the gap report to this Markdown file instead of stdout (requires --report)
    #[arg(short = 'o', long = "output", value_name = "FILE", requires = "report")]
    pub output: Option<PathBuf>,

    /// Compare two performance receipt JSON files (`--compare <BASE> <CAND>`)
    #[arg(long, num_args = 2, value_names = ["BASE", "CAND"], conflicts_with = "directory")]
    pub compare: Vec<PathBuf>,

    /// Write JSON or JSONL results to this file
    #[arg(long, value_name = "FILE")]
    pub json: Option<PathBuf>,

    /// Run on rented hardware and tear it down when the comparison finishes
    #[arg(long, value_enum)]
    pub on: Option<PerfRemote>,
}

#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum PerfRemote {
    Runpod,
    Droplet,
}

/// Corpus verification request; target names and case selection are interpreted by the harness.
///
/// Every expectation comes from the input file's own `+++ <format> stdin|stdout|stderr` sections;
/// a stream with no section is not compared, so a file with no sections passes when it compiles
/// and exits cleanly. A suite is a directory with a `corpus.toml`: each `case.toml` directory is
/// a case, and so is each other `.fab` file under its cases directory (options in an optional
/// `[case]` table of the file header).
///
/// Unified corpus command tree (embedded default, disk path override).
///
/// Subcommands (`list`, `search`, `show`, `emit`, `run`) inspect and verify the
/// embedded opt-in corpus by default. Passing `faber corpus <PATH> ...` without
/// a subcommand acts as a shorthand for `faber corpus run <PATH> ...`.
#[derive(clap::Args, Debug)]
#[command(args_conflicts_with_subcommands = true)]
pub struct CorpusArgs {
    /// Corpus subcommand (`list`, `search`, `show`, `emit`, `run`).
    #[command(subcommand)]
    pub command: Option<CorpusCommand>,

    /// Shorthand/compat arguments forwarded to `run` when no subcommand is given.
    #[command(flatten)]
    pub run: CorpusRunArgs,
}

impl CorpusArgs {
    /// Return the run arguments from either `CorpusCommand::Run` or the top-level shorthand.
    pub fn run_args(&self) -> &CorpusRunArgs {
        match &self.command {
            Some(CorpusCommand::Run(args)) => args,
            _ => &self.run,
        }
    }
}

/// Subcommands under `faber corpus`.
#[derive(Subcommand, Debug)]
pub enum CorpusCommand {
    /// List embedded corpus entries matching optional metadata filters
    List(CorpusListArgs),
    /// Search embedded corpus entries by full-text query and metadata filters
    Search(CorpusSearchArgs),
    /// Show an embedded corpus entry rendered in a reader locale
    Show(CorpusShowArgs),
    /// Emit live target-language code for an embedded corpus entry
    Emit(CorpusEmitArgs),
    /// Verify the embedded corpus or a corpus path/suite on disk
    Run(CorpusRunArgs),
}

/// Shared metadata filters for `faber corpus list` and `faber corpus search`.
#[derive(clap::Args, Debug, Default, Clone)]
pub struct CorpusFilterArgs {
    /// Filter by embedded suite (`reference`, `norma`, `product`)
    #[arg(long, value_name = "SUITE")]
    pub suite: Option<String>,

    /// Filter by primary term
    #[arg(long, value_name = "TERM")]
    pub term: Option<String>,

    /// Filter by entry kind (`case`, `reject`, `keyword`, etc.)
    #[arg(long, value_name = "KIND")]
    pub kind: Option<String>,

    /// Filter by category
    #[arg(long, value_name = "CATEGORY")]
    pub category: Option<String>,

    /// Filter by grammar production ID
    #[arg(long, value_name = "PRODUCTION")]
    pub grammar: Option<String>,

    /// Filter by related term
    #[arg(long, value_name = "TERM")]
    pub related: Option<String>,

    /// Filter by expected diagnostic code (implies `--reject`)
    #[arg(long, value_name = "CODE")]
    pub diagnostic: Option<String>,

    /// Include expected-failure (`diagnostics`) and non-canonical entries
    #[arg(long)]
    pub reject: bool,

    /// Emit machine-readable JSON output
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `faber corpus list`.
#[derive(clap::Args, Debug)]
pub struct CorpusListArgs {
    /// Reader locale for projected metadata (defaults to active package locale or `en`)
    #[arg(long, value_name = "LOCALE")]
    pub locale: Option<String>,

    /// Metadata filters and output format.
    #[command(flatten)]
    pub filter: CorpusFilterArgs,
}

/// Arguments for `faber corpus search`.
#[derive(clap::Args, Debug)]
pub struct CorpusSearchArgs {
    /// Full-text search query across metadata and source (multiple words accepted)
    #[arg(value_name = "QUERY", num_args = 1..)]
    pub query: Vec<String>,

    /// Reader locale for projected metadata (defaults to active package locale or `en`)
    #[arg(long, value_name = "LOCALE")]
    pub locale: Option<String>,

    /// Metadata filters and output format.
    #[command(flatten)]
    pub filter: CorpusFilterArgs,
}

/// Arguments for `faber corpus show`.
#[derive(clap::Args, Debug)]
pub struct CorpusShowArgs {
    /// Embedded corpus entry ID, file name, or unique term
    #[arg(value_name = "ID")]
    pub id: String,

    /// Reader locale to render the example in (defaults to active package locale or `en`)
    #[arg(long, value_name = "LOCALE")]
    pub locale: Option<String>,

    /// Emit machine-readable JSON output
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `faber corpus emit`.
#[derive(clap::Args, Debug)]
pub struct CorpusEmitArgs {
    /// Embedded corpus entry ID, file name, or unique term
    #[arg(value_name = "ID")]
    pub id: String,

    /// Target language to emit (`rust`, `go`, `ts`, `c`, `swift`, `python`, `sexp`, ...)
    #[arg(short = 't', long = "target", value_enum, value_name = "TARGET")]
    pub target: FaberCliTarget,

    /// Reader locale for diagnostics
    #[arg(long, value_name = "LOCALE")]
    pub locale: Option<String>,
}

/// Empty selector lists request its default case set; nonempty selectors are unioned, not
/// intersected. Clap parses comma lists but does not load a suite or validate its case inventory.
#[derive(clap::Args, Debug)]
pub struct CorpusRunArgs {
    /// Embedded suite/case ID or filesystem path (defaults to the embedded corpus)
    #[arg(value_name = "ID_OR_PATH")]
    pub input: Option<PathBuf>,

    /// Library-home override forwarded to source-running case commands; `None` uses each case manifest.
    #[command(flatten)]
    pub library: LibraryHomeArgs,

    /// Target to verify (clif-jit, interpreter, rust, or a target named in corpus.toml)
    #[arg(short = 't', long = "target", default_value = "clif-jit")]
    pub target: String,

    /// Only run suite cases whose id contains this substring. Selectors
    /// --domain, --category, --case and --filter all add up: a case runs when
    /// any one of them names it (union; nothing narrows or excludes)
    #[arg(long, value_name = "SUBSTRING")]
    pub filter: Option<String>,

    /// Run every case in these domains (comma list; adds to the other selectors).
    /// The suite's corpus.toml `domains` table defines them; a suite without one
    /// rejects this flag
    #[arg(long, value_name = "DOMAIN,...", value_delimiter = ',')]
    pub domain: Vec<String>,

    /// Run every case in these categories (comma list; adds to the other
    /// selectors). A suite without a `domains` table rejects this flag
    #[arg(long, value_name = "CATEGORY,...", value_delimiter = ',')]
    pub category: Vec<String>,

    /// Run these exact case ids (comma list; adds to the other selectors). An
    /// unknown id is an error
    #[arg(long = "case", value_name = "ID,...", value_delimiter = ',')]
    pub case: Vec<String>,

    /// Device the clif-jit target runs kernels on. The default, cpu, keeps a corpus run the
    /// same on every host and needs no GPU; name a GPU to verify kernel execution on it (for
    /// example `--domain gpu --device metal`). Other targets accept only cpu
    #[arg(long, default_value = "cpu", value_parser = ["cpu", "metal", "cuda", "amd"])]
    pub device: String,

    /// Build standard external targets with optimized release settings (`--release` for Rust,
    /// `-O2` without sanitizers for C, `-O` for Swift). Defaults to correctness builds;
    /// `faber perf` passes this automatically
    #[arg(long)]
    pub release: bool,
}

/// Shared source-input grammar for phase inspection commands (`lex`, `parse`, `mir`, `cli-ir`).
///
/// These commands inspect one source rather than a linked package. `commands/mod.rs` delegates
/// lex/parse/CLI inspection to compiler services; MIR inspection uses analyzed input. Path
/// reading and service failures are diagnosed by those adapters, not clap.
#[derive(clap::Args, Debug)]
pub struct InputArgs {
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

/// Source inspection inputs and library lookup override for MIR documents.
#[derive(clap::Args, Debug)]
pub struct MirInputArgs {
    #[command(flatten)]
    pub input: InputArgs,
    #[command(flatten)]
    pub library: LibraryHomeArgs,
}

/// Library inspection and verification commands.
#[derive(clap::Args, Debug)]
pub struct LibraryArgs {
    /// Selected library subcommand.
    #[command(subcommand)]
    pub command: LibraryCommand,
}

/// Library subcommands under `faber library`.
#[derive(Subcommand, Debug)]
pub enum LibraryCommand {
    /// Install a local source library or development plugin link
    Install(crate::commands::library_links::InstallArgs),
    /// List managed libraries and development plugin links
    List,
    /// Update managed libraries or inspect development plugin links
    Update(crate::commands::library_links::UpdateArgs),
    /// Remove a managed library or development plugin link
    Remove(crate::commands::library_links::RemoveArgs),

    /// Check a named library from the library home (dev checkout root only)
    #[command(long_about = CHECK_LIBRARY_LONG_ABOUT)]
    Check(CheckLibraryArgs),

    /// Verify a library package's target binding manifest
    #[command(long_about = VERIFY_LIBRARY_LONG_ABOUT)]
    Verify(VerifyLibraryArgs),
}

/// Named-provider interface-graph check, distinct from application package checking.
///
/// Dispatch applies library-home policy before `commands/check_library.rs` resolves the provider,
/// selects the source root, and analyzes its `.fab` graph. No artifacts or `.proba` tests are run.
#[derive(clap::Args, Debug)]
pub struct CheckLibraryArgs {
    /// Provider name resolved from the library home (`norma`, `triga`, …).
    /// v1 does not accept a path; use `faber check` for a package directory.
    pub name: String,

    /// Shared diagnostic presentation, locale, and warning-promotion policy.
    #[command(flatten)]
    pub diagnostics: DiagnosticsArgs,

    /// Primary library home (`--library-home` or `[paths] library_home`);
    /// Norma imports can fall back to the embedded copy when no local `norma/` exists.
    #[command(flatten)]
    pub library: LibraryHomeArgs,
}

/// MIR cost classifications. Clap accepts any `min_class` string; the handler restricts it to
/// supported C-class thresholds before lowering. No runtime timing is performed.
///
/// A path is required by the handler even though this argument grammar also permits empty input.
/// The handler validates the class spelling and owns JSON/text output and diagnostic exit policy.
#[derive(clap::Args, Debug)]
pub struct CostArgs {
    /// Emit the versioned JSON contract instead of the human report
    #[arg(long)]
    pub json: bool,

    /// Hide C-class sites cheaper than this class (default C0 includes all)
    #[arg(long = "min-class", value_name = "CLASS", default_value = "C0")]
    pub min_class: String,

    /// Shared diagnostic presentation, locale, and warning-promotion policy.
    #[command(flatten)]
    pub diagnostics: DiagnosticsArgs,

    /// Reader locale policy; `None` retains manifest and product defaults.
    #[command(flatten)]
    pub source: SourcePolicyArgs,

    /// Input file or package path (default: current directory)
    #[arg(default_value = ".", value_name = "PATH")]
    pub input: Vec<String>,

    /// Library-home override for import resolution (`LibraryHomeArgs`).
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

    /// Per-function cyclomatic complexity budget for this check (>= 1);
    /// overrides the baked-in default for this run
    #[arg(
        long = "complexity-budget",
        value_name = "N",
        value_parser = clap::value_parser!(u32).range(1..)
    )]
    pub complexity_budget: Option<u32>,

    /// Per-function cyclomatic complexity budget for `@ kernel` functions in
    /// this check (>= 1); advisory-only (never gates kernel admission);
    /// overrides the baked-in kernel default for this run
    #[arg(
        long = "kernel-complexity-budget",
        value_name = "N",
        value_parser = clap::value_parser!(u32).range(1..)
    )]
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

/// Arguments for `faber init`.
#[derive(clap::Args, Debug)]
#[command(after_help = "Examples:\n  faber init hello\n  faber init .")]
pub struct InitArgs {
    /// Target directory for the new package
    #[arg(default_value = ".", value_name = "PATH")]
    pub path: PathBuf,
}

/// Arguments for `faber library verify`.
#[derive(clap::Args, Debug)]
pub struct VerifyLibraryArgs {
    /// Target binding surface to verify.
    #[arg(short = 't', long = "target", default_value = "rust")]
    pub target: String,

    /// Shared diagnostic presentation, locale, and warning-promotion policy.
    #[command(flatten)]
    pub diagnostics: DiagnosticsArgs,

    /// Library package root or faber.toml path (default: current directory). Requires a faber.toml at the library root.
    #[arg(default_value = ".", value_name = "PATH")]
    pub input: PathBuf,
}

/// Reference explanation query; no Faber source is compiled.
///
/// Clap excludes conflicting search/list/codes/category/grammar/path/export/term forms and
/// restricts JSON to list, codes, grammar, path, export, or term output. An absent query still
/// reaches the handler's usage refusal. Locale strings are loaded later; diagnostic-shaped terms
/// use the diagnostic catalog rather than the language registry.
#[derive(clap::Args, Debug)]
#[command(group(clap::ArgGroup::new("json_target").args(["term", "list", "codes", "grammar", "path", "export"]).multiple(true)))]
#[command(group(clap::ArgGroup::new("diagnostics_locale_target").args(["term", "codes"]).multiple(true)))]
pub struct ExplainArgs {
    /// Emit a machine-readable JSON explanation (one term, --list, --codes, --grammar, --path, or --export)
    #[arg(long, requires = "json_target")]
    pub json: bool,

    /// Reader locale whose spellings terms and grammar rules are projected into (default: the
    /// current package's faber.toml `[locale]`, else en)
    #[arg(long = "locale", value_name = "LOCALE", conflicts_with = "path")]
    pub locale: Option<String>,

    /// Message language for diagnostic explanation text
    #[arg(
        long = "diagnostics-locale",
        value_name = "LOCALE",
        requires = "diagnostics_locale_target",
        conflicts_with_all = ["search", "list", "category", "grammar", "path", "export"]
    )]
    pub diagnostics_locale: Option<String>,

    /// Search across explain entries and show ranked matches
    #[arg(long, conflicts_with_all = ["list", "codes", "category", "grammar", "path", "export", "term", "json"])]
    pub search: Option<String>,

    /// List canonical explain terms
    #[arg(long, conflicts_with_all = ["search", "codes", "category", "grammar", "path", "export", "term"])]
    pub list: bool,

    /// List diagnostic codes available in the selected diagnostics locale pack
    #[arg(long, conflicts_with_all = ["search", "list", "category", "grammar", "path", "export", "term"])]
    pub codes: bool,

    /// List canonical and legacy entries in a category
    #[arg(long, conflicts_with_all = ["search", "list", "codes", "grammar", "path", "export", "term", "json"])]
    pub category: Option<String>,

    /// Show one live EBNF production from the embedded grammar catalog (projected to `--locale`)
    #[arg(
        long = "grammar",
        value_name = "PRODUCTION",
        conflicts_with_all = ["search", "list", "codes", "category", "path", "export", "term", "diagnostics_locale"]
    )]
    pub grammar: Option<String>,

    /// Extract `+++ latex explain` sections from a `.fab` file or directory (repeatable)
    #[arg(
        long = "path",
        value_name = "PATH",
        conflicts_with_all = ["search", "list", "codes", "category", "grammar", "export", "term", "locale", "diagnostics_locale"]
    )]
    pub path: Vec<PathBuf>,

    /// Export the complete reference and grammar catalog as one JSON document (for static docs)
    #[arg(
        long = "export",
        conflicts_with_all = ["search", "list", "codes", "category", "grammar", "path", "term", "diagnostics_locale"]
    )]
    pub export: bool,

    /// Term, alias, legacy spelling, or diagnostic code to explain
    #[arg(value_name = "TERM", conflicts_with_all = ["search", "list", "codes", "category", "grammar", "path", "export"])]
    pub term: Vec<String>,
}

impl ExplainArgs {
    /// Join positional term words into one lookup query, or `None` when no term was supplied.
    #[must_use]
    pub fn term_query(&self) -> Option<String> {
        if self.term.is_empty() {
            None
        } else {
            Some(self.term.join(" "))
        }
    }
}

/// Arguments for `faber repl`; execution requires a source build with cargo feature
/// `interpreter`. Official release binaries omit that runner and refuse the command.
/// The handler accumulates source cells and re-lowers them for evaluation after each input line.
#[derive(clap::Args, Debug)]
pub struct ReplArgs {
    /// Device for the REPL. The REPL runs only on the MIR interpreter, so `interpreter` is
    /// required; anything else is refused (`ENGINE001`). The runner exists only in a source
    /// build with cargo feature `interpreter`; use `fsh -c` for snippets on a release binary.
    #[arg(long, value_enum, value_name = "DEVICE")]
    pub device: Option<DeviceChoice>,

    /// Arguments available to script cells via `process.argv()`
    #[arg(allow_hyphen_values = true, last = true)]
    pub args: Vec<String>,
}

/// Engines `faber run --target` selects. Most build the package for a
/// compiled target and run the result; the retired `runner` spelling is kept
/// hidden only so dispatch can provide migration guidance.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum RunTarget {
    /// Retired spelling retained only to provide a clear migration error.
    #[value(name = "interpreter", hide = true)]
    Interpreter,
    /// Build and run the package as a Python program.
    #[value(name = "python")]
    Python,
    /// Build and run the package as a C program.
    #[value(name = "c")]
    C,
    /// Build and run the package as a Swift program.
    #[value(name = "swift")]
    Swift,
    /// Build the package as a Node project and run it with `node`.
    #[value(name = "ts")]
    Ts,
    /// Build the package as a Go module and run the built program.
    #[value(name = "go")]
    Go,
    /// Compile the package to native code in memory (Cranelift JIT) and run it
    /// in this process: no object file, no linker, nothing else installed.
    #[value(name = "clif-jit")]
    ClifJit,
}

/// Execution request for a source file, package, or ZIP archive.
///
/// With no explicit target, inputs run on the Cranelift JIT. Nothing falls back to the MIR
/// interpreter: a compile-time decline, and interpreter-only inputs (archives, shuffle seeds,
/// statistics without a native meter, cluster placement), are refused with `ENGINE001` before any
/// program execution; traps or nonzero exits after execution starts are never retried.
///
/// An explicit `clif-jit` target requires the JIT rather than falling back. Other targets build
/// and launch their package product. `--device interpreter` selects the MIR runner; other device
/// selections apply to kernel programs, while kernel-free programs use the ordinary host route.
/// Parseable engine names do not establish compiled-in support. `commands/run.rs` owns source
/// discovery, locale/device policy, program arguments and streams, statistics writes, and process
/// exit handling. Constructing this record starts none of those effects.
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
    /// program it declines. Only `--device interpreter` runs a program on the MIR interpreter.
    #[arg(long = "target", short = 't', value_enum, value_name = "TARGET")]
    pub target: Option<RunTarget>,

    /// Reader and diagnostic locale policy; `None` retains manifest and product defaults.
    #[command(flatten)]
    pub source: SourcePolicyArgs,

    /// Device selection for programs with kernels: `auto`, `interpreter`,
    /// `cpu`, `metal`, `cuda`, or `amd`. When omitted, the manifest `[device] device`
    /// wins; otherwise the default `auto` applies. Precedence: CLI > manifest
    /// > `auto`. An explicit device request for a kernel program never
    /// silently falls back: it fails closed before launch
    /// (`E_DEVICE_UNAVAILABLE` when this machine has no runtime for it,
    /// `E_DEVICE_NONE_ADMITTED` when the runtime finds no usable device).
    /// Kernel-free programs do not open a device: `interpreter` uses the MIR
    /// runner; explicit `cpu`, `metal`, `cuda`, or `amd` selections use the ordinary
    /// default host engine. `auto` retains its automatic device policy.
    /// `interpreter` on a program with kernels is plain sequential code on the
    /// MIR runner, the oracle device results are checked against: it lowers
    /// `@ kernel` functions as ordinary functions and runs them single-threaded.
    /// `cpu` runs kernels through the same device session as `metal` and
    /// `cuda`, using `--threads` workers shared across `--partitions` logical
    /// partitions. `auto` never picks `cpu`, and without an explicit
    /// `interpreter` or `cpu` a program that calls a kernel on a machine with no
    /// GPU is refused. `metal`, `cuda` and `amd` run kernels in process: Metal on
    /// Apple GPUs, CUDA through the NVIDIA driver with a PTX image built at
    /// run time (`clang` with the NVPTX target on `PATH`), AMD through the HIP
    /// runtime (`libamdhip64`, loaded at run time) with a gfx942 code object
    /// built at run time (`clang` with the AMDGPU target and `ld.lld`). A kernel that
    /// calls `exp`, `log`, `sin` or `cos` links the ROCm device libraries from
    /// `[device] amd_device_libs`, else `ROCM_PATH`, else `/opt/rocm`. `amd` runs one
    /// partition: `--partitions` above 1 is refused.
    #[arg(long = "device", value_enum, value_name = "DEVICE")]
    pub device: Option<DeviceChoice>,

    /// Worker count for the `cpu` device, or the emitted host target selected by `--target`.
    /// For `--device cpu`, the manifest `[device] threads` applies when absent, followed by
    /// the CPU device's half-core default. For emitted host targets, the count is baked into the
    /// program; absent a CLI or manifest count, it is computed at runtime. Valid for emitted
    /// `python`, `c`, `swift`, `go`, and `ts` targets, or with `--device cpu`. With a fixed
    /// count the emitted source gets that literal; otherwise it calculates half the host cores at
    /// runtime, at least one. No environment variable participates.
    #[arg(long = "threads", value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    pub threads: Option<u32>,

    /// Virtual partition count for the `cpu`, `metal` or `cuda` device (default 1). The CPU's
    /// logical device spans N partitions sharing one memory budget, one
    /// buffer store, and one pool of `--threads` workers. Each launch's
    /// workgroups are split into N contiguous ranges scheduled on that pool;
    /// increasing partitions never increases the worker count.
    /// Results are identical at any partition count. Valid with
    /// `--device cpu`, `--device metal` and `--device cuda`. Metal partitions
    /// share one buffer store and one command queue on the GPU. Split kernels
    /// dispatch each nonempty share in order; single-lane kernels and other
    /// whole-call stages execute once. No data moves between Metal
    /// partitions. On CUDA each partition is its own physical GPU: N takes
    /// the N lowest-ordinal healthy devices (`CUDA_VISIBLE_DEVICES` is
    /// applied first), each with its own memory, and fewer devices than N
    /// fails closed naming both counts. CUDA partitions copy every buffer to
    /// every GPU through the host and do not yet split kernels, so this
    /// proves placement and fail-closed admission, not a speedup. On emitted host targets
    /// `python`, `c`, `swift`, `go`, and `ts`, partitions are accepted and ignored: emitted
    /// programs do not select device clusters.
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
    /// default is a random seed per run. The shuffle exists only on the MIR
    /// interpreter, so it needs `--device interpreter` (refused otherwise)
    #[arg(long = "shuffle-seed", value_name = "N")]
    pub shuffle_seed: Option<u64>,

    /// Print developer diagnostics on stderr (device driver counters); never
    /// changes program output
    #[arg(long)]
    pub debug: bool,

    /// Arguments passed to the interpreted program (after --)
    #[arg(allow_hyphen_values = true, last = true)]
    pub args: Vec<String>,
}

/// Raw argument vector for `faber shell` (and the `fsh` multi-call symlink).
///
/// Option parsing stops at the first source selector (`<SCRIPT>`, `-c <VALUE>`, `-e <VALUE>`,
/// `-`, or `--`), forwarding every remaining token verbatim to `norma:process.argv()`.
#[derive(clap::Args, Debug)]
pub struct ShellArgs {
    /// Raw shell options, source selector, and trailing script arguments.
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    pub raw: Vec<std::ffi::OsString>,
}

impl RunArgs {
    /// Both statistics sinks (`--stats` and `--stats-file`) select the same measured run route.
    pub fn requests_run_stats(&self) -> bool {
        self.stats || self.stats_file.is_some()
    }
}

/// Membership and transport configuration for the device worker command.
///
/// Supports either a static topology file (`--config <FILE>`) or dynamic ephemeral mTLS
/// rendezvous join (`--join <HOST:PORT> --device <DEVICE>`). Clap enforces mode exclusivity;
/// credentials, connectivity, and device availability are checked by the worker runtime.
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

/// Arguments for `faber test`, whose handler runs each selected case on the Cranelift JIT.
///
/// Package/source discovery, filtering, lowering, and execution effects occur in the handler;
/// this grammar does not launch Cargo or rustc on the tested package. Empty selection options add
/// no constraint. Clap rejects zero timeouts; unsupported device or harness options are refused
/// later by the runner adapter.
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
    /// process. `cpu` dispatches its kernels through a CPU device session, as
    /// `faber run --device cpu` does; `auto` opens none and refuses a case that
    /// reaches a kernel by name. `interpreter` and the GPU devices
    /// are refused before a test runs; `--list` executes nothing and needs no
    /// device.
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
/// Invalid/overflowing `u64` spellings and zero return usage-error text for clap. `None` on the
/// containing field means the handler keeps its ordinary timeout policy, not a zero-second limit.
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

/// Arguments for `faber model`.
#[derive(clap::Args, Debug)]
pub struct ModelArgs {
    /// Subcommand for model operations.
    #[command(subcommand)]
    pub command: ModelCommand,
}

/// Model subcommands.
#[derive(clap::Subcommand, Debug)]
pub enum ModelCommand {
    /// Inspect safetensors file header metadata
    Inspect(ModelInspectArgs),
}

/// Arguments for `faber model inspect`; construction does not open the model.
/// The handler inspects and prints header metadata without executing inference or compiling code;
/// the model parser, not this argument record, determines which header properties are checked.
#[derive(clap::Args, Debug)]
pub struct ModelInspectArgs {
    /// Path to a .safetensors model file
    pub path: PathBuf,
}

#[cfg(test)]
#[path = "source_policy_test.rs"]
mod source_policy_tests;

#[cfg(test)]
#[path = "policy_test.rs"]
mod policy_tests;
