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

use clap::{Parser, Subcommand};
pub use faber_cli::cli_surface::*;
use faber_cli::package::DeviceChoice;
use std::path::PathBuf;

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

Four mutually exclusive format styles control how much surface syntax is
rewritten, selected via `--canonical`, `--compact`, `--common`, or the package
manifest key `[format] style = \"preserve\" | \"canonical\" | \"compact\" | \"common\"`
(CLI flags win over the manifest; stdin `-` has no package, so only flags apply):
- `preserve` (default): layout and vertical rhythm only; preserves authored
  keywords, glyphs, type spellings, annotations, inline comments, and block
  shapes while packing bare class/enum/union/interface members tightly.
- `--canonical`: completely whitespace-irrelevant explicit form — compact `{}`
  braces on empty marker annotations, inline comments promoted above their
  owning construct, always-braced bodies with explicit `pass` in
  empty blocks, method-form math (`x.sin()`),
  whitespace-invariant glyphs (`√`, `⌊⌋`, `⊔`/`⊓`, `⊺`, `⊂`/`⊆`, `⊏`/`⊑`),
  `↤` for redundant typed conversions, safe guillemets (`«…»`), expanded
  container/complex types (`tensor<f32, [4, 2]>`), short scalar widths (`f32`,
  `i32`, `u8`, `b8`, `d64`), and explicit await (`← await`).
- `--compact`: maximum shorthand sugar — bare marker annotations, inline
  comments kept inline, empty and `pass`-only blocks collapsed to same-line
  `{}`, compact `∴`/`then` single-return and single-statement
  bodies, fused type sugar (`tf32[4, 2]`, `vf32[4]`, `mf32[2, 2]`, `cf32`,
  `lb8`, `lf32`, `b8`), unshadowed prefix math words (`sin x`), shorthand await
  (`↢`), and integer `↑`/`↓` updates.
- `--common`: idiomatic middle-ground style for standard libraries and packages —
  expanded container/complex types with bare scalar widths, bare valueless marker
  annotations with braced value annotations, same-line `{}` empty blocks, inline
  comments kept inline, `\"…\"(x)` template sugar for eligible string-concat chains,
  keyword `then <stmt>` on standalone `if` guards and `guard` clauses only when
  the statement is a simple-condition `return`/`throw`/`break`/`continue` that
  fits the wrap width, `then <stmt>` on `case` arms, braced functions/methods
  and multi-branch
  `if`/`elif`/`else` chains, `∴ expr` on expression closures and single-return
  reductions, `↑`/`↓` integer updates, and author-preserved await (`← await`/`↢`)
  and math-prefix (`sin x`/`x.sin()`) spellings.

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

/// Long help explaining explicit bounded `capabilities` probing for `faber passes`.
const PASSES_LONG_ABOUT: &str = "\
List available HIR transformation passes and verify contract compatibility.

Discovers linked in-process passes and external `faber-pass-<name>`
executables in precedence order (retaining a single selected provider per
pass name), executes bounded `capabilities` probes against each selected
provider, and validates each descriptor against this binary's HIR protocol,
schema version, and 64-bit structural shape hash.

`faber passes` executes only bounded `capabilities` probes and never invokes
`transform`. Unavailable or malformed providers remain visible with
`available=no` (`\"available\": false` in `--json`) and an actionable refusal
reason rather than falling through or aborting the inventory.
";

/// Grouped root help template organizing visible subcommands into logical sections.
const ROOT_HELP_TEMPLATE: &str = "\
{before-help}{about-with-newline}
{usage-heading} {usage}

New to Faber? LLM agents, run these before writing code:
  faber skill read faber                Core syntax, bindings, functions, operators, traps
  faber skill read faber-types          Classes, enums, unions, records, optionals, matching
  faber skill read faber-collections    Strings, ascii, lists, maps, sets, ranges, indexing
  faber skill read faber-packages       faber.toml, imports, main args, tests, native builds
  faber skill read faber-errors         Error channels (`⇥`), do/catch, `⊥` defaults, panic
  faber skill read faber-norma          Standard-library quick start (`norma:*` modules)
  faber skill read faber-kernels        Shaped compute kernels (`kernel`, CPU / GPU devices)
  faber skill read faber-ide            Built-in LSP (`faber lsp`) and read-only MCP (`faber mcp serve`)
  faber doc norma                       List stdlib modules (`faber doc norma:<module>` for APIs)
  faber explain <term|type|glyph|code>  Keywords, built-in type methods, glyphs, diagnostics
  faber corpus search <words...>        Verified runnable examples (`corpus show <id>`)

Package & Execution:
  init       Create a new Faber package
  check      Run semantic analysis on a file or package
  build      Compile a file or package and write output to disk
  cache      Inspect, clean, garbage-collect, or audit the IR cache (status, clean, gc, doctor)
  run        Run Faber source (single file or package)
  shell      Run Faber scripts and inline snippets (`fsh`, `fsh -c`, `fsh -e`)
  test       Run test cases on the Cranelift JIT (no Cargo / rustc on the package)
  agent      Run the agent loop with in-process compiler services (spike)

Source & Reference:
  format     Format Faber source (HIR re-emit at the source's own locale)
  convert    Convert source between reader-locale surfaces
  emit       Compile to target for stdout
  ir         Export or strip out-of-place dual/standalone HIR documents (`export-dual`, `strip-dual`, `export-standalone`)
  doc        Render exported declarations with their signatures and doc comments
  explain    Explain a Faber glyph, keyword, or grammar term
  skill      List, read, or install embedded skills
  lsp        Run the built-in Language Server Protocol (LSP) server over stdio
  mcp        Run the built-in read-only Model Context Protocol (MCP) server over stdio
  cost       Report static runtime-cost classes over lowered MIR

Library & Verification:
  library    Check or verify Faber libraries (`check`, `verify`)
  corpus     Verify a corpus case or suite against the sections in its input files
  perf       Run performance benchmarks on a corpus suite, scenario directory, or .fab file
  targets    Show supported targets and current capability notes
  passes     List available HIR transformation passes and contract compatibility

Toolchain & Runtime:
  doctor     Show resolved library home, probing provenance, and availability
  debug      Inspect compiler phases and runtime ABI (`lex`, `parse`, `hir`, `air`, `mir`, `cli-ir`, `abi`, `device-kernels`)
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
    disable_version_flag = true
)]
pub struct Cli {
    /// Print version
    #[arg(short = 'V', long = "version")]
    pub version: bool,

    /// Verify the running binary's commit against origin release tags and rolling channels
    #[arg(long = "verify", requires = "version")]
    pub verify: bool,

    /// Inline Faber source for interpreted evaluation; `None` selects subcommand dispatch.
    /// An empty supplied string is still a command-string request, not missing input.
    #[arg(short = 'c', long = "command")]
    pub eval_source: Option<String>,

    /// Device for command-string evaluation (unavailable; use `fsh -c` or `fsh -e`).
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

    /// Inspect, clean, garbage-collect, or audit the package-local IR cache
    Cache(crate::commands::cache::CacheArgs),

    /// Verify a corpus case or suite against the sections in its input files
    Corpus(CorpusArgs),

    /// Run performance benchmarks on a corpus suite, scenario directory, or .fab file
    Perf(PerfArgs),

    /// List, read, or install embedded skills
    #[command(alias = "skills")]
    Skill(crate::commands::skills::SkillArgs),

    /// Show supported targets and current capability notes
    Targets(crate::commands::targets::TargetsArgs),

    /// List available HIR transformation passes and contract compatibility
    #[command(long_about = PASSES_LONG_ABOUT)]
    Passes(crate::commands::passes::PassesArgs),

    /// Run semantic analysis on a file or package
    #[command(long_about = CHECK_LONG_ABOUT)]
    Check(CheckArgs),

    /// Check or verify Faber libraries
    Library(LibraryArgs),

    /// Lift foreign source to Faber source using an installed lifter
    Lift(faber_cli::lift::LiftArgs),

    /// Show resolved library home, probing provenance, and availability
    Doctor(DoctorArgs),

    /// Check for or install a newer released faber (or `--edge` / `--danger-zone` rolling build)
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

    /// Run Faber source (single file or package)
    Run(RunArgs),

    /// Run Faber scripts and inline snippets (`fsh` entry point)
    #[command(disable_help_flag = true, disable_version_flag = true)]
    Shell(ShellArgs),

    /// Execute prepared device entries as a worker using an explicit membership configuration
    Worker(WorkerArgs),

    /// Run a recursive sub-cluster controller for multi-tier N-dimensional device meshes
    Controller(ControllerArgs),

    /// Unavailable interpreter REPL; use `fsh -c` or `fsh -e` for snippets.
    #[command(
        long_about = "The MIR interpreter REPL is no longer available. Use `fsh -c` or `fsh -e` to run snippets on the Cranelift JIT."
    )]
    Repl(ReplArgs),

    /// Run test cases on the Cranelift JIT (no Cargo / rustc on the package)
    Test(TestArgs),

    /// Compiler and runtime inspection commands
    Debug(DebugArgs),

    /// Compile to target for stdout (compatibility alias for `radix emit`)
    Emit(EmitArgs),

    /// Export or strip out-of-place dual and standalone HIR `.fab` documents
    Ir(IrArgs),

    /// Format Faber source (layout-only by default, or `--canonical` / `--compact` / `--common`)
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

    /// Run the official Faber Language Server Protocol (LSP) server over stdio
    Lsp(crate::commands::lsp::LspArgs),

    /// Run the official read-only Faber Model Context Protocol (MCP) server over stdio
    Mcp(crate::commands::mcp::McpArgs),

    /// Run the Faber agent loop with in-process compiler services (spike; requires the `agent` feature)
    Agent(crate::commands::agent::AgentArgs),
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
            Self::Ir(IrArgs {
                command: IrCommand::ExportDual(args),
            }) => (args.library.library_home.clone(), Some(args.input.clone())),
            Self::Ir(IrArgs {
                command: IrCommand::ExportStandalone(args),
            }) => (args.library.library_home.clone(), Some(args.input.clone())),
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
                command: DebugCommand::Air(args),
            }) => (
                args.library.library_home.clone(),
                args.input
                    .input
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
            | Self::Ir(_)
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
    /// and `faber doc norma:<module>` for an API, e.g. `faber doc norma:fs`.
    /// For built-in string methods, use `faber explain string`.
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

    /// Rewrite source into whitespace-irrelevant canonical Faber (braced annotations,
    /// promoted trailing comments, always-braced bodies, expanded container types,
    /// whitespace-invariant glyphs). Wins over manifest `[format] style`
    #[arg(long, conflicts_with_all = ["compact", "common"])]
    pub canonical: bool,

    /// Rewrite source into maximum shorthand sugar (bare annotations, compact `∴`/`ergo`
    /// bodies, fused type sugar, prefix math words, shorthand arrows). Wins over
    /// manifest `[format] style`
    #[arg(long, conflicts_with_all = ["canonical", "common"])]
    pub compact: bool,

    /// Rewrite source into the idiomatic middle-ground style (expanded container types,
    /// bare marker annotations, `then` guards/arms, braced functions and `if`/`else`
    /// chains, `∴` closures/reductions). Wins over manifest `[format] style`
    #[arg(long, conflicts_with_all = ["canonical", "compact"])]
    pub common: bool,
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
    /// Run a standalone FCH1 check-tier corpus target worker connecting to a coordinator
    Worker(CorpusWorkerArgs),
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

    /// Target to verify (clif-jit, rust, or a target named in corpus.toml)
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

    /// Opt-in unified multi-target coordinator: analyze each eligible entry once and share one
    /// native MIR across ISA and CLIF while qualifying C and Go independently. Defaults to
    /// `isa,clif-jit,c,go` unless `--targets` overrides the list.
    #[arg(long)]
    pub unified: bool,

    /// Use the optional resident C/Go static checker before unified builds.
    #[arg(long, requires = "unified")]
    pub static_preflight: bool,

    /// Path to the resident checker (defaults to `corpus-preflight` on PATH).
    #[arg(long, value_name = "PATH", requires = "static_preflight")]
    pub static_preflight_helper: Option<PathBuf>,

    /// Comma-separated targets for `--unified` or `--mesh` (supports `all` under `--mesh`).
    /// Rejected unless `--unified` or `--mesh` is also passed.
    #[arg(long = "targets", value_name = "TARGET,...", value_delimiter = ',')]
    pub targets: Vec<String>,

    /// Opt-in incremental HIR cache directory for `--unified` or `--mesh` (`#3006`). Skips
    /// redundant package analysis on verified cache hits while executing every requested target
    /// independently. Rejected unless `--unified` or `--mesh` is also passed.
    #[arg(long = "cache-dir", value_name = "DIR")]
    pub cache_dir: Option<PathBuf>,

    /// Opt-in FCH1 mesh-reactor coordinator loop (`faber corpus --mesh`). Cannot be combined
    /// with `--unified`.
    #[arg(long)]
    pub mesh: bool,

    /// Verification tier for `--mesh` (`check` or `run`).
    #[arg(long, value_name = "TIER", default_value = "check", requires = "mesh")]
    pub tier: String,

    /// Number of local compile workers for `--mesh` (defaults to `min(available_parallelism, 8)`).
    #[arg(
        long = "mesh-workers",
        alias = "workers",
        value_name = "N",
        requires = "mesh"
    )]
    pub mesh_workers: Option<usize>,

    /// Bind endpoint for `--mesh` (`unix://`, `tcp://`, `tls://`, `ws://`, `wss://`).
    /// Defaults to a private ephemeral Unix socket under a per-run temp directory.
    #[arg(long, value_name = "ADDR", requires = "mesh")]
    pub listen: Option<String>,

    /// TLS CA certificate path for `--mesh` (`tls://` / `wss://`).
    #[arg(long = "tls-ca", value_name = "PATH", requires = "mesh")]
    pub tls_ca: Option<PathBuf>,

    /// TLS certificate path for `--mesh` (`tls://` / `wss://`).
    #[arg(long = "tls-cert", value_name = "PATH", requires = "mesh")]
    pub tls_cert: Option<PathBuf>,

    /// TLS private key path for `--mesh` (`tls://` / `wss://`).
    #[arg(long = "tls-key", value_name = "PATH", requires = "mesh")]
    pub tls_key: Option<PathBuf>,

    /// Expected TLS server name override for `--mesh` (`tls://` / `wss://`).
    #[arg(long = "tls-server-name", value_name = "NAME", requires = "mesh")]
    pub tls_server_name: Option<String>,

    /// Pinned TLS peer fingerprint for `--mesh` (repeatable).
    #[arg(long = "tls-pinned-peer", value_name = "HASH", requires = "mesh")]
    pub tls_pinned_peers: Vec<String>,

    /// Custom WebSocket HTTP Upgrade header for `--mesh` (`KEY=VALUE`, repeatable).
    #[arg(long = "ws-header", value_name = "KEY=VALUE", requires = "mesh")]
    pub ws_headers: Vec<String>,

    /// Optional directory receiving per-target `<target>.jsonl` leg files under `--mesh`.
    #[arg(long = "out-dir", value_name = "DIR", requires = "mesh")]
    pub out_dir: Option<PathBuf>,

    /// Grace window (ms) waiting for workers to register before refusing unavailable targets.
    #[arg(
        long = "wait-workers-ms",
        value_name = "MS",
        default_value_t = 2_000,
        requires = "mesh"
    )]
    pub wait_workers_ms: u64,

    /// Do not spawn local compile or target workers; wait only for external/remote workers.
    #[arg(long = "no-local-workers", requires = "mesh")]
    pub no_local_workers: bool,

    /// Optional path to the external native FCH1 C/Go check worker binary.
    #[arg(long = "c-go-worker", value_name = "PATH", requires = "mesh")]
    pub c_go_worker: Option<PathBuf>,

    /// Optional path to the external native FCH1 TypeScript check worker script or binary.
    #[arg(long = "ts-worker", value_name = "PATH", requires = "mesh")]
    pub ts_worker: Option<PathBuf>,

    /// Optional path to the external native FCH1 Python check worker script or binary.
    #[arg(long = "python-worker", value_name = "PATH", requires = "mesh")]
    pub python_worker: Option<PathBuf>,
}

/// Arguments for `faber corpus worker`.
#[derive(clap::Args, Debug)]
pub struct CorpusWorkerArgs {
    /// Coordinator endpoint (`unix://`, `tcp://`, `tls://`, `ws://`, `wss://`).
    #[arg(long, value_name = "ADDR")]
    pub connect: String,

    /// Comma-separated built-in targets to serve (`rust,swift,metal,llvm,wgsl,cuda,amd,stablehlo`).
    #[arg(long, value_name = "TARGET,...", value_delimiter = ',')]
    pub targets: Vec<String>,

    /// Unique worker ID advertising `corpus:w/<worker-id>`.
    #[arg(long = "worker-id", value_name = "ID")]
    pub worker_id: Option<String>,

    /// Mesh node ID (`< coord-node-id` for non-WS transports).
    #[arg(long = "node-id", value_name = "U16")]
    pub node_id: Option<u16>,

    /// Coordinator mesh node ID (defaults to `65000`).
    #[arg(long = "coord-node-id", value_name = "U16")]
    pub coord_node_id: Option<u16>,

    /// Concurrent job slots hosted by this worker.
    #[arg(long, value_name = "N", default_value_t = 1)]
    pub slots: usize,

    /// Verification tier (`check` or `run`).
    #[arg(long, value_name = "TIER", default_value = "check")]
    pub tier: String,

    /// Optional cache directory for prebuilt runtime artifacts (`rust`, `swift`).
    #[arg(long = "cache-dir", value_name = "DIR")]
    pub cache_dir: Option<PathBuf>,

    /// TLS CA certificate path (`tls://` / `wss://`).
    #[arg(long = "tls-ca", value_name = "PATH")]
    pub tls_ca: Option<PathBuf>,

    /// TLS certificate path (`tls://` / `wss://`).
    #[arg(long = "tls-cert", value_name = "PATH")]
    pub tls_cert: Option<PathBuf>,

    /// TLS private key path (`tls://` / `wss://`).
    #[arg(long = "tls-key", value_name = "PATH")]
    pub tls_key: Option<PathBuf>,

    /// Expected TLS server name override (`tls://` / `wss://`).
    #[arg(long = "tls-server-name", value_name = "NAME")]
    pub tls_server_name: Option<String>,

    /// Pinned TLS peer fingerprint (repeatable).
    #[arg(long = "tls-pinned-peer", value_name = "HASH")]
    pub tls_pinned_peers: Vec<String>,

    /// Custom WebSocket HTTP Upgrade header (`KEY=VALUE`, repeatable).
    #[arg(long = "ws-header", value_name = "KEY=VALUE")]
    pub ws_headers: Vec<String>,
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

/// Arguments for the unavailable interpreter REPL.
#[derive(clap::Args, Debug)]
pub struct ReplArgs {
    /// Device for the unavailable interpreter REPL.
    #[arg(long, value_enum, value_name = "DEVICE")]
    pub device: Option<DeviceChoice>,

    /// Arguments available to script cells via `process.argv()`
    #[arg(allow_hyphen_values = true, last = true)]
    pub args: Vec<String>,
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
