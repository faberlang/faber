//! Corpus suites judge each target against the case's applicable oracle.
//!
//! Stream sections and `[case.expect]`/`[expect]` describe the program. Target configuration
//! may also provide an exit and output oracle when backend behavior differs. Suite target
//! tables are tool recipes, not outcomes. No shared or per-target runtime result is loaded.
//!
//! Cases report `pass`, `fail`, `refused` with diagnostic identity, or `not-applicable` when
//! there is no program for the selected lane (for example a test-only input). A diagnostic
//! oracle must match every declared token. Named target capability refusals are distinct from
//! source errors, tool failures, crashes, timeouts, and wrong output; none of those is an expected
//! failure. A completed run returns zero regardless of its verdicts. Configuration/setup errors
//! retain classified nonzero exits. Consumers decide policy from JSON rows, not process status.
//!
//! Fixtures are read before execution; bounded children drain both pipes and kill their process
//! group on timeout. Per-case workspaces and file-oracle directories prevent stale output reuse.
//! Ordered case rows and a final summary go to stdout; human summaries go to stderr. Target
//! executors live under `corpus/` and use the same case-owned oracle and refusal judging.

pub(crate) use faber_cli_core::corpus_shared as shared;

/// Worker count for parallel corpus execution.
///
/// Honors `FABER_CORPUS_WORKERS` when set to a positive integer; otherwise scales
/// with host logical CPUs (up to 16) rather than capping multi-core machines at 4.
fn corpus_worker_count(case_count: usize) -> usize {
    const DEFAULT_MAX_WORKERS: usize = 16;
    let limit = std::env::var("FABER_CORPUS_WORKERS")
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map_or(1, usize::from)
                .min(DEFAULT_MAX_WORKERS)
        });
    limit.min(case_count.max(1))
}

/// WHY: both Rust corpus lanes (`--target canonical`, `--target rust`) drive the external
/// `faber-emit-rust` plugin and build against the private Rust runtime sources. The public
/// export omits their executors and that runtime, so the `corpus-rust` feature gates them.
#[cfg(feature = "corpus-rust")]
mod canonical;
#[cfg(feature = "mir-clif")]
mod clif_jit;
#[cfg(test)]
#[path = "cpu_threads_test.rs"]
mod cpu_threads_test;
mod embedded;
mod external;
#[cfg(test)]
#[path = "file_oracle_test.rs"]
mod file_oracle_test;
mod fixture;
#[cfg(unix)]
mod fork_control;
#[cfg(test)]
#[path = "go_target_diagnostics_test.rs"]
mod go_target_diagnostics_test;
mod isolation;
mod manifest;
pub(crate) mod mesh;
#[cfg(target_os = "macos")]
mod metal_dispatch;
#[cfg(target_os = "macos")]
mod metal_process;
mod metal_scheduler;
pub(crate) mod metal_worker;
#[cfg(feature = "hir-faber")]
pub mod native_roundtrip;
#[cfg(test)]
#[path = "reference_discovery_test.rs"]
mod reference_discovery_test;
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "mir-clif"))]
mod resident_isa;
#[cfg(test)]
#[path = "runner_test.rs"]
mod runner_test;
#[cfg(feature = "corpus-rust")]
mod rust;
mod selection;
#[cfg(test)]
#[path = "selection_test.rs"]
mod selection_test;
mod sibling;
mod standard_targets;
#[cfg(test)]
#[path = "standard_targets_test.rs"]
mod standard_targets_test;
mod static_preflight;
mod stream_drain;
mod supervisor;
#[cfg(test)]
#[path = "target_binding_test.rs"]
mod target_binding_test;
#[cfg(test)]
#[path = "target_diagnostics_test.rs"]
mod target_diagnostics_test;
mod test_section;
mod unified;
mod unified_cache;
mod unified_targets;
pub(crate) mod unified_worker;

use faber_cli_core::cli::{CorpusArgs, CorpusCommand, CorpusRunArgs};
use faber_cli_core::embedded_corpus;
use faber_cli_core::exit_status;
use faber_cli_core::package;
use fixture::{Fixture, Golden, InputSections, read_input_sections, stdin_stream};
use serde::Deserialize;
use serde_json::{Value, json};
#[cfg(test)]
use shared::{ChildError, DrainMessage, collect_drains};
use shared::{directory_entries, parse_toml, run_bounded};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::{Output, Stdio};
use std::time::{Duration, Instant};

/// File name that marks a directory as a case.
const CASE_MANIFEST: &str = "case.toml";
/// A directory holding one (and no `case.toml`) is a package case.
const PACKAGE_MANIFEST: &str = "faber.toml";

/// Default wall-clock bound, in seconds, for a case child; individual run pins may override it.
/// Setup uses at least this bound, while process cleanup can add drain grace.
const CASE_TIMEOUT_SECS: u64 = 120;
/// CPU kernel thread-count sweep used by case targets with `engine = "cpu"` and no explicit list.
const DEFAULT_CPU_THREADS: [u32; 5] = [1, 2, 3, 7, 8];
/// Bound for one suite-level step shared by every case: a batched Cargo build or a
/// target prepare command. Those compile many members at once and legitimately outlast
/// a single case.
const SUITE_STEP_TIMEOUT: Duration = Duration::from_secs(600);
/// Iterate diagnostics with refusals before advisory warnings, preserving source order per group.
///
/// Analysis can report warnings before a later target error; corpus reasons lead with the blocker
/// while retaining the original order within each severity group.
pub(crate) fn diagnostics_error_first<'a>(
    diagnostics: &'a [radix::Diagnostic],
) -> impl Iterator<Item = &'a radix::Diagnostic> + 'a {
    diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error())
        .chain(
            diagnostics
                .iter()
                .filter(|diagnostic| !diagnostic.is_error()),
        )
}

/// One suite's `corpus.toml`, read from the suite root. `deny_unknown_fields`
/// keeps a misspelled key from silently configuring nothing: an unknown key
/// fails the load instead of being ignored.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SuiteManifest {
    /// Manifest version; only `1` loads, any other is rejected in `load_suite`.
    version: u32,
    /// Directory, relative to the suite root, searched recursively for cases
    /// (`find_cases` looks for `case.toml` markers and single-file `.fab` cases inside it).
    /// Like `[roots]` it is trusted configuration and may traverse upwards
    /// (`../../corpus/behavior`) to serve a case container outside the suite; only an
    /// absolute path is refused.
    cases_dir: PathBuf,
    /// Explicit case list, relative to `cases_dir`, used instead of discovery when non-empty: each
    /// entry is a `.fab` file, a package directory, or a `case.toml` directory. For a container
    /// whose cases sit inside larger packages (a simulation's `smoke/` package).
    #[serde(default)]
    cases: Vec<PathBuf>,
    /// Metadata group inherited by self-describing cases whose header names none.
    group: Option<String>,
    /// True when the `rust` and `canonical` lanes must run against the runtime
    /// embedded in this binary rather than a path the suite configures; the
    /// suite then must not set those targets' `runtime` at all.
    #[serde(default)]
    embedded_only: bool,
    /// The `[targets.<name>]` recipe table. Only the selected target's recipe
    /// is loaded; the built-in executors (`interpreter`, `clif-jit`) need none, and
    /// a standard target the table does not name falls back to the harness
    /// default recipe (`standard_targets.rs`), so this table is overrides only.
    #[serde(default)]
    targets: BTreeMap<String, SuiteTarget>,
    /// Named input directories (`[roots]`), which may be outside the suite. A case selects one
    /// with `input_root`; its canonicalized input must remain inside that canonical root.
    #[serde(default)]
    roots: BTreeMap<String, PathBuf>,
    /// Domain name to its categories; the partition `--domain`/`--category` select by.
    #[serde(default)]
    domains: BTreeMap<String, Vec<String>>,
    /// Group-level target expectations. Roundtrip may declare a group's inputs not applicable.
    #[serde(default)]
    expectations: BTreeMap<String, BTreeMap<String, GroupExpectation>>,
    /// Category of each product package, which has no corpus frontmatter. The
    /// generator reads it; the loader only checks the categories are in the table.
    #[serde(default)]
    product_categories: BTreeMap<String, String>,
    /// Performance runner configuration ignored by the correctness suite loader.
    #[serde(default, rename = "perf")]
    _perf: Option<toml::Value>,
}

/// One group-level expectation; supported only for the roundtrip no-op declaration.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GroupExpectation {
    outcome: String,
    reason: Option<String>,
}

/// One `[targets.<name>]` recipe: how the `external` lane turns a case's
/// emitted source into a runnable artifact. The built-in executors (`interpreter`,
/// `clif-jit`) use none of this; `rust` reads only `runtime` and `release`,
/// `canonical` only `runtime`;
/// `gpu` reads only `mode`. Command lists are templates whose `{suite}`,
/// `{runtime}`, `{workspace}`, `{case_dir}`, `{source}` and `{artifact}`
/// placeholders the lane substitutes before spawning.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct SuiteTarget {
    /// Path to the target's runtime library. `None` is allowed outside the Rust lanes, or when
    /// `embedded_only` will supply it. Rust lanes require a directory with `Cargo.toml`.
    /// Configured paths are resolved relative to the suite, checked, and canonicalized at load.
    runtime: Option<PathBuf>,
    /// Named executable providing the target runtime, checked on PATH before cases run.
    runtime_tool: Option<String>,
    /// Execution shape the `external` lane takes: `external` (the default),
    /// `build`, `emit`, `roundtrip`, `mir` or `none`. The lane validates the
    /// rest of the recipe against the mode (for example `external` needs
    /// `extension` and `run`).
    mode: Option<String>,
    /// Emitter name handed to `faber emit -t <emit>` to produce the case source.
    emit: Option<String>,
    /// File extension for the emitted source and the built artifact.
    extension: Option<String>,
    /// Suite-level command run once before any case (typically a runtime
    /// build), shared by every case and bounded by the suite-step timeout.
    #[serde(default)]
    prepare: Vec<String>,
    /// Command that compiles the emitted source into `{artifact}`.
    #[serde(default)]
    build: Vec<String>,
    /// Command that runs the case, with the case's `args` appended.
    #[serde(default)]
    run: Vec<String>,
    /// Run command for a package case whose `faber build` printed a linked
    /// artifact; without it the case runs `run` like a single-file emit.
    #[serde(default)]
    package_run: Vec<String>,
    /// Build every input, single files included, through the product command
    /// `faber build -t <emit>` (one step that emits, links and prints the
    /// linked artifact), then run that artifact with `run`. The lane then
    /// exercises the same code as a user's build instead of a hand-written
    /// emit-and-link recipe.
    #[serde(default)]
    product: bool,
    /// Build the optimized profile: `faber build --release` for every product
    /// or package build this lane runs, and `cargo build --release` on the
    /// `rust` lane. A suite that measures speed (`corpus/bench`) sets it; a
    /// correctness suite leaves it off and builds the debug profile.
    #[serde(default)]
    release: bool,
    /// Interpreter contract supplied by the selected target recipe, never from suite TOML.
    #[serde(skip)]
    interpreter_requirement: Option<package::python_version::InterpreterRequirement>,
    /// Extra files written into the case workspace before building (a
    /// `go.mod`, a module map), each a template expanded with the lane's paths.
    #[serde(default)]
    files: BTreeMap<PathBuf, String>,
    /// Symlinks created in the case workspace (for example a runtime into
    /// `node_modules`); the value is the expanded link destination.
    #[serde(default)]
    links: BTreeMap<PathBuf, String>,
    /// Exact stdout lines replaced before comparison: a run may print paths or
    /// timings that differ between machines, so the golden pins the stable text.
    #[serde(default)]
    stdout_lines: BTreeMap<String, String>,
    /// The emitted program bakes its worker count into the artifact, so a CPU
    /// thread sweep emits and rebuilds once per count with `--threads N` on the
    /// emit command instead of appending the flag to the artifact's run argv.
    #[serde(default)]
    emit_threads: bool,
}

/// A suite after loading, for one selected target: the validated cases in
/// suite order, that target's recipe (absent for the built-in executors), and
/// the domain table the selectors partition by, when the suite has one.
struct LoadedSuite {
    /// Case records sorted by manifest path; selection retains their relative order.
    cases: Vec<Case>,
    /// Selected recipe with resolved runtime context; `None` for `interpreter` and `clif-jit`.
    recipe: Option<SuiteTarget>,
    /// Whether the selected recipe came from the harness defaults.
    from_default: bool,
    /// Validated category partition, or `None` when the suite declares no domains.
    domains: Option<selection::DomainTable>,
}

/// A suite after discovery: manifest parsed, cases found and loaded, tags validated.
/// Carries the manifest fields the recipe phase still needs, so
/// `load_suite_with_profile` can continue from this result without re-reading
/// the manifest. Discovery resolves no recipe and checks no runtime, so a
/// host without a target's toolchain can still prove the walk completes.
struct DiscoveredSuite {
    /// The manifest's `[targets]` recipe overrides, consumed by the recipe phase.
    targets: BTreeMap<String, SuiteTarget>,
    /// Whether `rust`/`canonical` lanes pin the embedded runtime.
    embedded_only: bool,
    /// Discovered cases in deterministic path order, domains filled from the table.
    cases: Vec<Case>,
    /// Validated category partition when the manifest declares one.
    domains: Option<selection::DomainTable>,
}

/// One `case.toml` as written, before paths and expectations are resolved by
/// `parse_case`. `deny_unknown_fields` keeps a misspelled key from silently
/// dropping a pin: an unknown key fails the case load instead.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CaseManifest {
    /// Manifest version; only `1` loads.
    version: u32,
    /// Case id overriding the default (the manifest's path relative to the
    /// cases root, with `/` separators).
    id: Option<String>,
    /// Optional metadata group, independent of target outcomes.
    group: Option<String>,
    /// Category in the suite's `[domains]` partition; required once the suite
    /// has a table, and its domain then fills `Case::domain`.
    category: Option<String>,
    /// Domain the case claims; optional, but must agree with the category's.
    domain: Option<String>,
    /// Name of a suite `[roots]` entry the `input` is resolved inside. When
    /// set, the case's working directory becomes the input's own directory
    /// rather than the manifest's.
    input_root: Option<String>,
    /// The case's input, relative to the manifest directory or to `input_root`.
    input: PathBuf,
    /// Program arguments for the run, unless the target pin overrides them.
    #[serde(default)]
    args: Vec<String>,
    /// Default output and exit oracle, used unless a target supplies its own.
    expect: Option<RawExpected>,
    /// Per-target invocation options and optional backend-specific oracle.
    #[serde(default)]
    targets: BTreeMap<String, TargetOptions>,
    /// Performance scenario configuration consumed by `faber perf`.
    #[serde(default, rename = "perf")]
    _perf: Option<toml::Value>,
}

/// The `[case]` table of a single-file case's header: what `case.toml` carries, minus the keys
/// that locate the case (`version`, `id`, `input`, `input_root`). `deny_unknown_fields` applies to
/// this table only; the rest of the header belongs to the corpus and the compiler.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CaseHeader {
    /// Expectation group this case inherits pins from (see `CaseManifest::group`).
    group: Option<String>,
    /// Category in the suite's `[domains]` partition.
    category: Option<String>,
    /// Domain the case claims; must agree with the category's.
    domain: Option<String>,
    /// Program arguments for the run, unless the target pin overrides them.
    #[serde(default)]
    args: Vec<String>,
    /// Default output and exit oracle, used unless a target supplies its own.
    expect: Option<RawExpected>,
    /// Per-target invocation options and optional backend-specific oracle.
    #[serde(default)]
    targets: BTreeMap<String, TargetOptions>,
}

/// A case read from its manifest or file header but not yet resolved for a target: where it is,
/// what it asked for, and the sections of its input.
#[derive(Clone)]
struct CaseSpec {
    /// Case id for rows and diagnostics.
    id: String,
    /// Absolute input path: a `.fab` source or a package directory.
    input: PathBuf,
    /// Working directory for the case's children.
    dir: PathBuf,
    /// True when the input was selected through a suite `input_root`: the case then always has an
    /// oracle (default exit 0), and its working directory is the input's own.
    #[allow(dead_code)]
    rooted: bool,
    /// True for a case that is its own input file (a suite file or a bare input). Such a case
    /// may leave everything unasserted and falls back to an ordinary `pass` pin.
    single_file: bool,
    /// See `CaseManifest::group`.
    group: Option<String>,
    /// See `CaseManifest::category`.
    category: Option<String>,
    /// See `CaseManifest::domain`.
    domain: Option<String>,
    /// See `CaseManifest::args`.
    args: Vec<String>,
    /// See `CaseManifest::expect`.
    expect: Option<RawExpected>,
    /// See `CaseManifest::targets`.
    targets: BTreeMap<String, TargetExpectation>,
    /// Reject-oracle tokens from a single-file header's top-level `diagnostics`
    /// key, in the written order; empty when the header carries no key.
    diagnostics: Vec<String>,
    /// A source frontmatter `[build].target` limits this case to the declared target.
    bound_target: Option<String>,
    /// The source requires a device rather than the CPU lane.
    needs_device_only: bool,
    /// The input header's top-level `category` (reference frontmatter); it becomes the case's
    /// category only in a suite that declares `[domains]` (`CaseOverlay`).
    frontmatter_category: Option<String>,
    /// The streams the input file declares.
    sections: InputSections,
}

/// The case-owned `[expect]` table from a manifest or header. Field meanings are documented
/// on `Expected`; stdout and stderr goldens are input sections, never per-target overlays.
#[derive(Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawExpected {
    /// Exact exit code required (see `Expected::exit`).
    exit: Option<i32>,
    /// Set when any nonzero exit satisfies the oracle.
    exit_nonzero: Option<bool>,
    /// Fragment that must appear somewhere in stdout.
    stdout_contains: Option<String>,
    /// Fragment(s) that must appear somewhere in stderr: a single string pins one fragment, a
    /// list pins each independently (a code assertion beside the refusal detail it requires).
    #[serde(default, deserialize_with = "stderr_fragments")]
    stderr_contains: Vec<String>,
    /// SHA-256 oracles for named output files, relative to the lane's fresh output directory.
    /// Each path must be passed as an argument using `{file:<path>}`.
    files: Option<Vec<FileOracle>>,
    /// Permit an exit-only pass without an output assertion. Normal run judging still compares
    /// any supplied goldens/fragments; see `Expected::check_only` for the library fallback.
    check_only: Option<bool>,
}

/// SHA-256 expectation for one output file produced by a case's run.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileOracle {
    /// Output path relative to the fresh per-run directory.
    path: PathBuf,
    /// Expected SHA-256 digest as 64 hexadecimal characters.
    sha256: String,
}

/// Read a stderr-fragment pin written as one string or as a list. A list keeps a case's
/// diagnostic-code fragment beside the refusal detail it also requires, so adding the detail
/// cannot silently replace the code assertion.
fn stderr_fragments<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(String),
        Many(Vec<String>),
    }
    match OneOrMany::deserialize(deserializer)? {
        OneOrMany::One(fragment) => Ok(vec![fragment]),
        OneOrMany::Many(fragments) if fragments.is_empty() => Err(serde::de::Error::custom(
            "stderr_contains must not be an empty list",
        )),
        OneOrMany::Many(fragments) => Ok(fragments),
    }
}

/// The case-owned output oracle, with `exit = 0` and `exit_nonzero = false` defaulted.
/// `None`-valued fields are not "not yet computed" — they mean this run is
/// not compared on that axis at all.
struct Expected {
    /// Exit code the run must produce, ignored while `exit_nonzero` is set.
    exit: i32,
    /// Any nonzero exit satisfies the oracle: the case pins "fails", not a
    /// specific failure code (a trap or a signal exit also qualifies).
    exit_nonzero: bool,
    /// Golden stdout, the input's stdout section; `None` leaves stdout unchecked.
    stdout: Option<Fixture>,
    /// Golden stderr, the input's stderr section; `None` leaves stderr unchecked.
    stderr: Option<Fixture>,
    /// Fragment stdout must contain (used where a full golden is too brittle).
    stdout_contains: Option<String>,
    /// Fragments stderr must each contain; empty leaves stderr unchecked.
    stderr_contains: Vec<String>,
    /// Permit an exit-only execution pass when no output oracle is supplied. Normal run judging
    /// still compares other output assertions. On the runner lane this also permits the no-entry
    /// fallback: a passing pin is then judged only by check/lower success, ignoring output oracles.
    check_only: bool,
}

impl Expected {
    /// Whether the case expects a status-zero exit.
    ///
    /// Only a clean exit judges the stderr golden byte for byte: stderr is then the program's own
    /// output. A case that expects failure (`exit_nonzero` or an exact nonzero `exit`) pins the
    /// failure with `stderr_contains`, and its stderr section documents the reference wording,
    /// whatever a compile-time warning or the target's own trap text adds around it.
    fn expects_clean_exit(&self) -> bool {
        !self.exit_nonzero && self.exit == 0
    }
}

/// Per-target execution configuration and optional backend-specific oracle.
#[derive(Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct TargetOptions {
    args: Option<Vec<String>>,
    device_mode: Option<faber_cli_core::cli::DeviceMode>,
    /// Per-target CPU worker count sweep. An explicit CPU engine without a list uses the
    /// corpus defaults; `None` leaves the target's ordinary invocation unchanged.
    engine: Option<String>,
    threads: Option<Vec<u32>>,
    timeout_secs: Option<u64>,
    /// Target-specific exit and output oracle, when behavior differs by backend.
    expect: Option<RawExpected>,
    /// Target-specific diagnostic identities, replacing the shared header oracle.
    diagnostics: Option<Vec<String>>,
    /// Target-specific opt-in to accept the case, overriding shared header diagnostics.
    accepts: Option<bool>,
}

impl From<TargetOptions> for TargetExpectation {
    fn from(options: TargetOptions) -> Self {
        let rejects = options.diagnostics.is_some();
        Self {
            accepts: options.accepts.unwrap_or(false),
            rejects,
            reject_tokens: options.diagnostics.unwrap_or_default(),
            args: options.args,
            device_mode: options.device_mode,
            engine: options.engine,
            threads: options.threads,
            timeout_secs: options.timeout_secs,
            expect: options.expect,
            ..Self::pass()
        }
    }
}

/// Resolved invocation settings and rejection/applicability facts, never deserialized.
#[derive(Clone)]
struct TargetExpectation {
    outcome: Outcome,
    group_declared_noop: bool,
    /// Canonical's execution phase, derived by the loader rather than recorded per target.
    phase: Option<String>,
    args: Option<Vec<String>>,
    device_mode: Option<faber_cli_core::cli::DeviceMode>,
    engine: Option<String>,
    /// Explicit thread list, or the corpus defaults when `engine = "cpu"`.
    threads: Option<Vec<u32>>,
    reason: Option<String>,
    timeout_secs: Option<u64>,
    accepts: bool,
    rejects: bool,
    reject_tokens: Vec<String>,
    expect: Option<RawExpected>,
}

impl TargetExpectation {
    /// Default invocation state, before applying the case's own rejection/applicability facts.
    fn pass() -> Self {
        Self {
            outcome: Outcome::Pass,
            group_declared_noop: false,
            phase: None,
            args: None,
            device_mode: None,
            engine: None,
            threads: None,
            reason: None,
            timeout_secs: None,
            accepts: false,
            rejects: false,
            reject_tokens: Vec::new(),
            expect: None,
        }
    }
}

/// Case applicability, synthesized from the program's own metadata.
#[derive(Clone, Copy)]
enum Outcome {
    Pass,
    Rejects,
    NotApplicable,
}

#[derive(Clone, Copy)]
enum Judged {
    Pass,
    Rejects,
}

impl Outcome {
    fn judged(self) -> Option<Judged> {
        match self {
            Self::Pass => Some(Judged::Pass),
            Self::Rejects => Some(Judged::Rejects),
            Self::NotApplicable => None,
        }
    }
}

/// One case, fully resolved for the selected target and ready to execute.
/// Built by `parse_case` and `parse_source_case` (suite cases) or `single_case` (a bare input); the
/// executors only read it and never mutate it.
struct Case {
    /// Case id for rows and diagnostics: the manifest's `id`, the manifest
    /// directory's path relative to the cases root, or a single-file case's own path relative to
    /// the cases root. Not a filesystem path — a suite may pin any string.
    id: String,
    /// Category in the suite's `[domains]` partition, filled by
    /// `DomainTable::tag_cases` (and the domain with it).
    category: Option<String>,
    /// Domain assigned from the category by `DomainTable::tag_cases`; `None` without a table.
    domain: Option<String>,
    /// Working directory for every child process of the case: the manifest
    /// directory (the file's directory for a single-file case), or the input's own directory for
    /// a rooted input, so a program's relative file reads behave as they would for a user.
    dir: PathBuf,
    /// Absolute input path: a `.fab` source or a package directory.
    input: PathBuf,
    /// Program arguments for the run: the target pin's `args` when it set
    /// any, else the manifest's. The in-memory lanes pass them after `--`;
    /// the external lane appends them to its run command.
    args: Vec<String>,
    /// File oracles written in `[expect].files`, checked after the program's run exits.
    file_oracles: Vec<FileOracle>,
    /// Stdin fixture piped to the run (the input's stdin section); `None` gives the child an
    /// empty, closed stdin.
    stdin: Option<Fixture>,
    /// Merged output oracle. `None` means neither rooting, a written expect table, nor a pass pin
    /// required one; it is not an unfinished computation. Not-applicable records can still carry
    /// an oracle but never judge it. Accessors report missing required data as a case failure.
    expect: Option<Expected>,
    /// The selected target's pin for this case.
    target: TargetExpectation,
    /// Wall-clock bound for the run phase (`timeout_secs`, or the default
    /// case bound). Setup phases use `setup_timeout` instead.
    timeout: Duration,
    /// The input has a `+++ faber test` section. The runner lane runs it with `faber test` and
    /// folds the result into the case; the other lanes judge the program only.
    has_tests: bool,
    /// The input has no program, only a test section: on the runner lane the tests are the whole
    /// case, and every other lane reports it not applicable.
    test_only: bool,
    /// The source declares no expected result without a device.
    needs_device_only: bool,
    /// A single-file case with no explicit execution oracle may be declaration-only.
    implicit_library: bool,
}

impl Case {
    /// The expectation of a case that runs and compares. Validation guarantees it for
    /// passing cases; a miss is reported as a case failure, never a panic.
    fn expected(&self) -> Result<&Expected, String> {
        self.expect
            .as_ref()
            .ok_or_else(|| format!("{}: case has no expectation to compare", self.id))
    }

    /// Bound for a case's setup phases: emit, build, verify, and format.
    ///
    /// `timeout` (from `timeout_secs`) bounds the run phase only. A case may pin a
    /// short run bound to probe a hanging program; setup phases keep the default
    /// bound, or the case's own bound when it is larger.
    fn setup_timeout(&self) -> Duration {
        self.timeout.max(Duration::from_secs(CASE_TIMEOUT_SECS))
    }

    /// SHA-256 of the case's input file, or of a directory input's sorted file tree.
    /// This travels with each result so the comparator can distinguish a changed case from a
    /// regression against an older version of that case.
    fn fingerprint(&self) -> Option<String> {
        case_fingerprint(&self.input)
    }
}

/// SHA-256 of a case input file, or of a directory input's sorted file tree.
fn case_fingerprint(input: &Path) -> Option<String> {
    fn append(path: &Path, root: &Path, bytes: &mut Vec<u8>) -> std::io::Result<()> {
        let metadata = fs::symlink_metadata(path)?;
        if metadata.is_dir() {
            let mut entries = fs::read_dir(path)?
                .map(|entry| entry.map(|entry| entry.path()))
                .collect::<Result<Vec<_>, _>>()?;
            entries.sort();
            for entry in entries {
                append(&entry, root, bytes)?;
            }
        } else if metadata.is_file() {
            let relative = path.strip_prefix(root).unwrap_or(path);
            bytes.extend_from_slice(relative.to_string_lossy().as_bytes());
            bytes.push(0);
            bytes.extend_from_slice(&fs::read(path)?);
            bytes.push(0);
        }
        Ok(())
    }

    let mut bytes = Vec::new();
    append(input, input, &mut bytes).ok()?;
    Some(handroll::sha256_hex(&bytes))
}

/// One summary status shared by every target: failures win, otherwise at least one judged result
/// is required. Callers count reproduced `rejects` with `passed`, and not-applicable in neither
/// success count. An empty or all-not-applicable run returns `no-applicable-cases`.
fn summary_status(passed: usize, refused: usize, failed: usize) -> &'static str {
    if failed != 0 {
        "fail"
    } else if passed == 0 && refused == 0 {
        "no-applicable-cases"
    } else {
        "pass"
    }
}

/// Load and select cases, dispatch the selected executor, or execute the runner lane here.
///
/// `args.input` is made absolute. Bare source/package inputs support only `interpreter` and `clif-jit`
/// and cannot use suite selectors. Suite loading validates every discovered case before applying
/// the union of selectors. Runtime/recipe requirements are checked independently of compiled-in
/// target gates.
///
/// Reads manifests and input files, may materialize an embedded runtime, and launches this binary as a
/// child for runner cases. Other lanes own their workspace writes and child tools. Runner workers
/// claim independent cases and the main thread prints their rows in suite order, with the summary
/// last; bounded-child errors fail a row and do not stop subsequent cases.
///
/// # Errors
///
/// Invocation, load, feature, and executor setup failures terminate through classified exits.
/// Completed runs exit 1 for failures or no applicable cases and return normally on success;
/// dispatched executors can also return on success. This is not a `Result`-returning API.
///
/// # Panics
///
/// Runner worker panics are resumed on the main thread so an internal failure cannot disappear
/// as a missing verdict.
/// Why a `--device` does not fit the run's target, if it does not. Only the clif-jit lane takes a
/// device; on any other target a GPU name would be ignored, and a run that silently checked the
/// CPU instead must not read as a device verification.
pub(crate) fn device_misuse(device: &str, target: &str) -> Option<String> {
    (device != "cpu" && target != "clif-jit").then(|| {
        format!(
            "--device {device} applies to the clif-jit target only (this run's target is {target})"
        )
    })
}

pub fn cmd_corpus(args: &CorpusArgs) {
    match &args.command {
        Some(CorpusCommand::List(list_args)) => embedded::cmd_list(list_args),
        Some(CorpusCommand::Search(search_args)) => embedded::cmd_search(search_args),
        Some(CorpusCommand::Show(show_args)) => embedded::cmd_show(show_args),
        Some(CorpusCommand::Emit(emit_args)) => embedded::cmd_emit(emit_args),
        Some(CorpusCommand::Run(run_args)) => cmd_corpus_run(run_args),
        Some(CorpusCommand::Worker(worker_args)) => {
            mesh::coordinator_cli::execute_worker(worker_args);
        }
        None => cmd_corpus_run(&args.run),
    }
}

enum ResolvedCorpusInput {
    /// A single filesystem path or materialized suite directory.
    Path(PathBuf),
    /// All active materialized embedded suites (pathless `faber corpus run`).
    EmbeddedAllSuites(Vec<PathBuf>),
    /// One embedded entry resolved within its materialized suite so target recipes stay available.
    EmbeddedCase { suite_dir: PathBuf, case_id: String },
}

fn active_embedded_suite_dirs(root: &Path) -> Vec<PathBuf> {
    let entries = embedded_corpus::index().unwrap_or_else(|err| fail_config(&err));
    let mut suites = std::collections::BTreeSet::new();
    for entry in entries {
        suites.insert(entry.suite.as_str());
    }
    let mut dirs = Vec::new();
    for suite in suites {
        let dir = root.join(suite);
        if dir.is_dir() && dir.join("corpus.toml").is_file() {
            dirs.push(dir);
        }
    }
    dirs
}

fn resolve_corpus_run_input(input: Option<&Path>) -> ResolvedCorpusInput {
    let Some(raw_input) = input else {
        let root =
            embedded_corpus::materialize_corpus_root().unwrap_or_else(|err| fail_config(&err));
        let suite_dirs = active_embedded_suite_dirs(&root);
        if suite_dirs.is_empty() {
            fail_config("no embedded corpus suites are available in this build");
        }
        return ResolvedCorpusInput::EmbeddedAllSuites(suite_dirs);
    };
    let abs = package::absolutize_path(raw_input);
    if abs.exists() {
        return ResolvedCorpusInput::Path(abs);
    }
    if let Some(raw_str) = raw_input.to_str() {
        let trimmed = raw_str.trim_start_matches("corpus/").trim_end_matches('/');
        if matches!(trimmed, "reference" | "norma" | "product") {
            let root =
                embedded_corpus::materialize_corpus_root().unwrap_or_else(|err| fail_config(&err));
            let suite_dir = root.join(trimmed);
            if suite_dir.is_dir() {
                return ResolvedCorpusInput::Path(suite_dir);
            }
        }
        if let Ok(entry) = embedded_corpus::resolve_entry(raw_str) {
            let root =
                embedded_corpus::materialize_corpus_root().unwrap_or_else(|err| fail_config(&err));
            let suite_dir = root.join(&entry.suite);
            let suite_prefix = format!("{}/", entry.suite);
            if suite_dir.is_dir()
                && suite_dir.join("corpus.toml").is_file()
                && let Some(case_id) = entry.id.strip_prefix(&suite_prefix)
            {
                return ResolvedCorpusInput::EmbeddedCase {
                    suite_dir,
                    case_id: case_id.to_owned(),
                };
            }
            return ResolvedCorpusInput::Path(if entry.is_package {
                root.join(&entry.id)
            } else {
                root.join(&entry.entry_file)
            });
        }
    }
    ResolvedCorpusInput::Path(abs)
}

fn cmd_corpus_run(args: &CorpusRunArgs) {
    if std::env::var_os("FABER_CORPUS_METAL_RESIDENT").is_some() {
        #[cfg(target_os = "macos")]
        metal_dispatch::execute(args);
        #[cfg(not(target_os = "macos"))]
        fail_unavailable("resident Metal corpus requires macOS");
        return;
    }
    if args.mesh {
        mesh::coordinator_cli::execute_mesh(args);
        return;
    }
    if args.unified {
        unified::execute(args);
        return;
    }
    if !args.targets.is_empty() {
        fail_usage("--targets applies only with --unified or --mesh");
    }
    if args.cache_dir.is_some() {
        fail_usage("--cache-dir applies only with --unified or --mesh");
    }
    // Checked before anything else, ahead of every target's dispatch.
    if let Some(message) = device_misuse(&args.device, &args.target) {
        fail_config(&message);
    }
    match resolve_corpus_run_input(args.input.as_deref()) {
        ResolvedCorpusInput::Path(input) => cmd_corpus_run_path(args, &input, None),
        ResolvedCorpusInput::EmbeddedCase { suite_dir, case_id } => {
            let named = [
                ("--filter", args.filter.is_some()),
                ("--domain", !args.domain.is_empty()),
                ("--category", !args.category.is_empty()),
                ("--case", !args.case.is_empty()),
            ];
            if let Some((flag, _)) = named.iter().find(|(_, given)| *given) {
                fail_usage(&format!(
                    "{flag} cannot be combined with a single embedded case ID"
                ));
            }
            cmd_corpus_run_path(args, &suite_dir, Some(&case_id));
        }
        ResolvedCorpusInput::EmbeddedAllSuites(suite_dirs) => {
            if suite_dirs.len() == 1 {
                cmd_corpus_run_path(args, &suite_dirs[0], None);
                return;
            }
            run_multiple_embedded_suites(args, &suite_dirs);
        }
    }
}

fn run_multiple_embedded_suites(args: &CorpusRunArgs, suite_dirs: &[PathBuf]) {
    let faber = std::env::current_exe()
        .unwrap_or_else(|error| fail(&format!("cannot locate faber executable: {error}")));
    let mut ran_any = false;
    let mut last_empty_message = None;
    let mut exit_code: Option<i32> = None;

    let profile = recipe_profile(args.release);
    for suite_dir in suite_dirs {
        let suite =
            load_suite_with_profile(suite_dir, &args.target, profile).unwrap_or_else(|e| e.exit());
        let selectors = selection::Selectors {
            domains: args.domain.clone(),
            categories: args.category.clone(),
            cases: args.case.clone(),
            filter: args.filter.clone(),
        };
        match selection::select(suite.cases, suite.domains.as_ref(), &selectors) {
            Ok(_) => {}
            Err(selection::SelectionError::Empty(message)) => {
                last_empty_message = Some(message);
                continue;
            }
            Err(selection::SelectionError::Usage(message)) => fail_usage(&message),
        }
        ran_any = true;
        let mut child = faber_package::cli_command_for(&faber);
        child.arg("corpus").arg("run").arg(suite_dir);
        child.args(["--target", &args.target]);
        child.args(["--device", &args.device]);
        if args.release {
            child.arg("--release");
        }
        if let Some(lib_home) = &args.library.library_home {
            child.arg("--library-home").arg(lib_home);
        }
        if let Some(filter) = &args.filter {
            child.args(["--filter", filter]);
        }
        for domain in &args.domain {
            child.args(["--domain", domain]);
        }
        for category in &args.category {
            child.args(["--category", category]);
        }
        for case in &args.case {
            child.args(["--case", case]);
        }
        let status = child
            .status()
            .unwrap_or_else(|error| fail(&format!("failed to invoke faber for suite: {error}")));
        if !status.success() {
            exit_code = Some(status.code().unwrap_or(exit_status::FAILURE));
        }
    }
    if !ran_any {
        fail_usage(
            last_empty_message
                .as_deref()
                .unwrap_or("no embedded corpus cases matched the given selectors"),
        );
    }
    if let Some(code) = exit_code {
        std::process::exit(code);
    }
}

fn cmd_corpus_run_path(args: &CorpusRunArgs, input: &Path, pinned_case: Option<&str>) {
    let started = Instant::now();
    let discovering = Instant::now();
    let suite = if input.is_dir() && input.join("corpus.toml").is_file() {
        let mut suite = load_suite_with_profile(input, &args.target, recipe_profile(args.release))
            .unwrap_or_else(|error| error.exit());
        let cases = pinned_case.map_or_else(|| args.case.clone(), |id| vec![id.to_owned()]);
        let selectors = selection::Selectors {
            domains: if pinned_case.is_some() {
                Vec::new()
            } else {
                args.domain.clone()
            },
            categories: if pinned_case.is_some() {
                Vec::new()
            } else {
                args.category.clone()
            },
            cases,
            filter: if pinned_case.is_some() {
                None
            } else {
                args.filter.clone()
            },
        };
        suite.cases = selection::select(suite.cases, suite.domains.as_ref(), &selectors)
            .unwrap_or_else(|error| match error {
                selection::SelectionError::Usage(message)
                | selection::SelectionError::Empty(message) => fail_usage(&message),
            });
        suite
    } else {
        // A bare input has no recipe to drive a toolchain, so only the
        // built-in executors accept it: every recipe-driven target needs a
        // suite that names it under `[targets]`.
        let named = [
            ("--filter", args.filter.is_some()),
            ("--domain", !args.domain.is_empty()),
            ("--category", !args.category.is_empty()),
            ("--case", !args.case.is_empty()),
        ];
        if let Some((flag, _)) = named.iter().find(|(_, given)| *given) {
            fail_usage(&format!("{flag} applies only to a suite"));
        }
        // The built-in executors (`interpreter`, `clif-jit`) run the input through
        // this faber binary itself; every other target is recipe-driven.
        if !matches!(args.target.as_str(), "interpreter" | "clif-jit") {
            fail_usage("non-interpreter targets require a suite with a target recipe");
        }
        LoadedSuite {
            cases: vec![single_case(input, &args.target).unwrap_or_else(|error| error.exit())],
            recipe: None,
            from_default: false,
            domains: None,
        }
    };
    let discover_ms = ms(discovering);
    if let Some(requirement) = suite
        .recipe
        .as_ref()
        .and_then(|recipe| recipe.interpreter_requirement.as_ref())
    {
        if let Err(diagnostic) = package::python_version::check_interpreter_requirement(requirement)
        {
            package::fail_with_diagnostic(&diagnostic);
        }
    }
    let faber = std::env::current_exe()
        .unwrap_or_else(|error| fail(&format!("cannot locate faber executable: {error}")));
    let library_home = args
        .library
        .library_home
        .as_deref()
        .map(package::absolutize_path);
    faber_cli_core::commands::configure_embedded_library_fallback_if_needed(true);
    // Each executor owns its reporting and failure exits. Return after a successful dispatch
    // so those same cases cannot accidentally run again on the default runner lane.
    #[cfg(feature = "corpus-rust")]
    if args.target == "rust" {
        if let Err(message) = faber_package::emitter_protocol::discover("rust") {
            fail_unavailable(&message);
        }
        rust::execute(
            &suite.cases,
            &input,
            suite
                .recipe
                .as_ref()
                .and_then(|item| item.runtime.as_deref())
                .unwrap_or_else(|| fail_config("rust target requires [targets.rust] runtime")),
            suite.recipe.as_ref().is_some_and(|item| item.release),
            &faber,
            library_home.as_deref(),
            discover_ms,
            started,
        );
        return;
    }
    if args.target == "canonical" {
        #[cfg(not(feature = "corpus-rust"))]
        fail_unavailable(
            "canonical corpus target requires a faber build with feature `corpus-rust`",
        );
        #[cfg(feature = "corpus-rust")]
        {
            if let Err(message) = faber_package::emitter_protocol::discover("rust") {
                fail_unavailable(&message);
            }
            canonical::execute(
                &suite.cases,
                &input,
                suite
                    .recipe
                    .as_ref()
                    .and_then(|item| item.runtime.as_deref())
                    .unwrap_or_else(|| {
                        fail_config("canonical target requires [targets.canonical] runtime")
                    }),
                &faber,
                library_home.as_deref(),
                discover_ms,
                started,
            );
            return;
        }
    }
    if args.target == "clif-jit" {
        #[cfg(not(feature = "mir-clif"))]
        fail_unavailable("clif-jit corpus target requires a faber build with feature `mir-clif`");
        #[cfg(feature = "mir-clif")]
        {
            clif_jit::execute(
                &suite.cases,
                &faber,
                &args.device,
                library_home.as_deref(),
                discover_ms,
                started,
            );
            return;
        }
    }
    if matches!(args.target.as_str(), "isa" | "llvm") {
        #[cfg(not(feature = "lir"))]
        fail_unavailable(&format!(
            "{} corpus target requires a faber build with feature `lir`",
            args.target
        ));
    }
    if suite.from_default && standard_targets::requires_external_emitter(&args.target) {
        if let Err(message) = faber_package::emitter_protocol::discover(&args.target) {
            fail_unavailable(&message);
        }
    }
    if args.target == "interpreter" {
        fail_unavailable("interpreter corpus target was retired; use --target clif-jit");
    }
    external::execute(
        &suite.cases,
        &input,
        &args.target,
        suite
            .recipe
            .as_ref()
            .unwrap_or_else(|| fail_config("external target requires a suite target recipe")),
        &faber,
        library_home.as_deref(),
        discover_ms,
        started,
    );
}

/// Build the one-case "suite" for a bare input (no `corpus.toml`). The case is judged like a
/// single-file suite case: its stream sections are its oracle and stdin, a missing section is not
/// checked, and with no `[case]` header it pins an ordinary `pass` with the default runner bound,
/// an empty argv, and exit 0. A package input carrying a `case.toml` loads that manifest exactly
/// as a suite case, so its declared args and target pins apply; a package without one takes its
/// sections from its entry unit. A manifestless directory whose fallback entry is missing but
/// which holds exactly one `.fab` source names that source as its sections and case input, with
/// the directory still the id and working directory; a directory with several `.fab` sources and
/// no `main.fab` stays unresolved. A manifestless directory with a discovered entry and a test
/// section uses that entry as its case input so the test step can run it.
///
/// `input` must be absolute (the command absolutizes it first). A package whose entry cannot be
/// discovered returns a classified diagnostic, and so does an input that does not exist; a file
/// with no parent is a configuration error. Only `interpreter` and `clif-jit` reach here, so the
/// header's or manifest's target pins are read for `target` with the usual `clif-jit` fallback.
fn single_case(input: &Path, target: &str) -> Result<Case, SuiteError> {
    let spec = single_case_spec(input)?;
    Ok(resolve_case(spec, target, &BTreeMap::new(), None)?)
}

/// Read a bare `.fab` file or package directory into a target-independent `CaseSpec`.
fn single_case_spec(input: &Path) -> Result<CaseSpec, SuiteError> {
    let manifest_path = input.join(CASE_MANIFEST);
    if input.is_dir() && manifest_path.is_file() {
        let text = fs::read_to_string(&manifest_path).map_err(|error| {
            SuiteError::with_status(
                exit_status::NO_INPUT,
                format!("cannot read {}: {error}", manifest_path.display()),
            )
        })?;
        let cases_root = input
            .parent()
            .ok_or_else(|| format!("input has no parent: {}", input.display()))?;
        return Ok(manifest_case_spec(
            &text,
            &manifest_path,
            cases_root,
            &BTreeMap::new(),
        )?);
    }
    let mut unit = if input.exists() {
        section_unit(input)?
    } else {
        discover_entry(input)?
    };
    let mut case_input = input.to_path_buf();
    if input.is_dir() && !unit.exists() && !input.join(PACKAGE_MANIFEST).is_file() {
        if let Some(source) = single_source(input) {
            unit = source.clone();
            case_input = source;
        }
    }
    let sections = read_input_sections(&unit)?;
    if input.is_dir()
        && !input.join(PACKAGE_MANIFEST).is_file()
        && unit.is_file()
        && sections.has_tests
    {
        case_input = unit;
    }
    let id = input.display().to_string();
    let dir = if input.is_dir() {
        input.to_path_buf()
    } else {
        input
            .parent()
            .ok_or_else(|| format!("input has no parent: {}", input.display()))?
            .to_path_buf()
    };
    Ok(single_file_spec(id, case_input, dir, sections)?)
}

/// The only `.fab` file directly inside `dir`, when there is exactly one.
fn single_source(dir: &Path) -> Option<PathBuf> {
    let mut source = None;
    for entry in fs::read_dir(dir).ok()? {
        let path = entry.ok()?.path();
        if path.is_file() && path.extension().is_some_and(|ext| ext == "fab") {
            if source.is_some() {
                return None;
            }
            source = Some(path);
        }
    }
    source
}

/// The file whose sections declare a case's streams: a package's entry unit, otherwise the input.
fn section_unit(input: &Path) -> Result<PathBuf, SuiteError> {
    if input.is_dir() {
        discover_entry(input)
    } else {
        Ok(input.to_path_buf())
    }
}

/// Discover a package input's entry unit, classifying a failure by its diagnostic.
fn discover_entry(input: &Path) -> Result<PathBuf, SuiteError> {
    package::discover_package(input)
        .map(|spec| spec.entry)
        .map_err(|diagnostic| {
            SuiteError::with_status(
                exit_status::status_for_diagnostic(&diagnostic),
                diagnostic.message,
            )
        })
}

/// Build the spec of a case that is its own input: the `[case]` table of the input's header (none
/// is an all-default case) and its top-level `diagnostics` reject oracle, with the sections
/// already read from the same input.
fn single_file_spec(
    id: String,
    input: PathBuf,
    dir: PathBuf,
    sections: InputSections,
) -> Result<CaseSpec, String> {
    let (header, diagnostics, frontmatter_category, bound_target, needs_device_only) =
        match sections.header.as_deref() {
            None => (None, Vec::new(), None, None, false),
            Some(text) => {
                let mut table: toml::Table = toml::from_str(text).map_err(|error| {
                    format!("{id}: invalid header in {}: {error}", input.display())
                })?;
                let diagnostics = header_diagnostics(&table)
                    .map_err(|reason| format!("{id}: {reason} in {}", input.display()))?;
                let frontmatter_category = table
                    .get("category")
                    .and_then(toml::Value::as_str)
                    .map(str::to_owned);
                let bound_target = frontmatter_build_target(&table);
                let needs_device_only = frontmatter_needs_device(&table);
                let header = table
                    .remove("case")
                    .map(toml::Value::try_into::<CaseHeader>)
                    .transpose()
                    .map_err(|error| {
                        format!("{id}: invalid [case] in {}: {error}", input.display())
                    })?;
                (
                    header,
                    diagnostics,
                    frontmatter_category,
                    bound_target,
                    needs_device_only,
                )
            }
        };
    let header = header.unwrap_or(CaseHeader {
        group: None,
        category: None,
        domain: None,
        args: Vec::new(),
        expect: None,
        targets: BTreeMap::new(),
    });
    Ok(CaseSpec {
        id,
        input,
        dir,
        rooted: false,
        single_file: true,
        group: header.group,
        category: header.category,
        domain: header.domain,
        args: header.args,
        expect: header.expect,
        targets: header
            .targets
            .into_iter()
            .map(|(name, options)| (name, options.into()))
            .collect(),
        diagnostics,
        bound_target,
        needs_device_only,
        frontmatter_category,
        sections,
    })
}

fn frontmatter_needs_device(table: &toml::Table) -> bool {
    table.get("no_expected").and_then(toml::Value::as_str) == Some("needs-device")
}

/// Read the source-owned package target from frontmatter, when it is a string.
fn frontmatter_build_target(table: &toml::Table) -> Option<String> {
    let target = table
        .get("build")
        .and_then(toml::Value::as_table)
        .and_then(|build| build.get("target"))
        .and_then(toml::Value::as_str)?;
    if target == "clif-jit" {
        return None;
    }
    corpus_binding_target(target)?;
    Some(target.to_owned())
}

fn corpus_binding_target(target: &str) -> Option<&str> {
    manifest::canonical_binding_target(target)
}

/// The reject-oracle tokens a single-file header declares: the `["CODE:issue", ...]`
/// `diagnostics` key the corpus reject exempla carry and `scripta/grammar-reject-harness`
/// enforces, or the singular `diagnostic` key a reject exemplum uses to name its intended
/// refusal. Both are the case's own declaration, so either yields the same oracle. Storage is
/// canonical — the wrapped and dotted shapes the retired sidecars wrote are refused here rather
/// than normalized — and duplicate tokens are collapsed in first-seen order; `Err` names the
/// file-level problem for the caller to prefix with the case id.
fn header_diagnostics(table: &toml::Table) -> Result<Vec<String>, String> {
    let mut tokens = Vec::new();
    if let Some(value) = table.get("diagnostic") {
        let text = value
            .as_str()
            .ok_or_else(|| format!("diagnostic must be a \"CODE:issue\" token, got {value}"))?;
        push_diagnostic_token(&mut tokens, text, "diagnostic")?;
    }
    let Some(value) = table.get("diagnostics") else {
        return Ok(tokens);
    };
    let raw = value.as_array().ok_or_else(|| {
        "diagnostics must be a non-empty list of \"CODE:issue\" tokens".to_owned()
    })?;
    if raw.is_empty() {
        return Err("diagnostics must be a non-empty list of \"CODE:issue\" tokens".to_owned());
    }
    for entry in raw {
        let text = entry
            .as_str()
            .ok_or_else(|| format!("diagnostics entries must be strings, got {entry}"))?;
        push_diagnostic_token(&mut tokens, text, "diagnostics entries")?;
    }
    Ok(tokens)
}

/// Validate one canonical flat `[EWI]nnnn` or legacy `CODE:issue` token and append it unless
/// already present.
fn push_diagnostic_token(tokens: &mut Vec<String>, text: &str, what: &str) -> Result<(), String> {
    if radix::module::diagnostics::is_flat_diagnostic_code(text) {
        if !tokens.iter().any(|token| token == text) {
            tokens.push(text.to_owned());
        }
        return Ok(());
    }
    // Legacy `CODE:issue`: `CODE` is uppercase letters with optional digits (SEM010, PARSE001,
    // CODEGEN001…), and the issue is the identifier after the colon; anything else — including the
    // sidecar wrappers `error[…]` and the dotted `CODE.issue` — is refused so the key stores one
    // canonical shape.
    let Some((code, issue)) = text.split_once(':') else {
        return Err(format!(
            "{what} must be \"CODE:issue\" or flat \"[EWI]nnnn\" tokens, got {text:?}"
        ));
    };
    let shaped = !code.is_empty()
        && code
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
        && code.bytes().next().is_some_and(|b| b.is_ascii_uppercase())
        && !issue.is_empty()
        && issue
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.');
    if !shaped {
        return Err(format!(
            "{what} must be \"CODE:issue\" or flat \"[EWI]nnnn\" tokens, got {text:?}"
        ));
    }
    if !tokens.iter().any(|token| token == text) {
        tokens.push(text.to_owned());
    }
    Ok(())
}

/// Read `corpus.toml` at an absolute suite `root`, discover every case for `target`, and resolve
/// its recipe/runtime. Returns cases sorted by manifest path, with domain/category tags validated;
/// selection happens later. Ordinary configured runtimes are canonicalized for stable generated
/// manifests. Embedded Rust runtimes are obtained through product materialization instead.
///
/// # Errors
///
/// Returns `SuiteError` before any case runs: unreadable manifest/tree/runtime resolution uses
/// `NO_INPUT`, a target with neither a suite recipe nor a harness default uses `USAGE` (as does a
/// standard default that cannot be served here), an unavailable embedded runtime uses
fn recipe_profile(release: bool) -> standard_targets::RecipeProfile {
    if release {
        standard_targets::RecipeProfile::Release
    } else {
        standard_targets::RecipeProfile::Correctness
    }
}

/// Load a corpus suite using the default correctness recipe profile.
#[cfg(test)]
fn load_suite(root: &Path, target: &str) -> Result<LoadedSuite, SuiteError> {
    load_suite_with_profile(root, target, standard_targets::RecipeProfile::Correctness)
}

/// Parse a suite manifest, discover its cases, and validate their tags for `target`.
///
/// Invalid versions, manifests, cases, or domains — including a case with no category under a
/// `[domains]` table — use `CONFIG`; a target neither the suite nor the harness's standard set
/// can serve is a usage error found before any case is read. Discovery is target-parameterized
/// only through each case's resolved expectations, and resolves no recipe or runtime, so a
/// missing tool or runtime directory cannot fail here. External command-template validation
/// remains in the external executor. Unrooted input existence is deliberately not checked here.
/// A suite after discovery, before per-target case resolution.
struct DiscoveredSpecs {
    targets: BTreeMap<String, SuiteTarget>,
    embedded_only: bool,
    group: Option<String>,
    expectations: BTreeMap<String, BTreeMap<String, GroupExpectation>>,
    specs: Vec<CaseSpec>,
    domains: Option<selection::DomainTable>,
}

/// Read and version-check `corpus.toml` at `root`.
fn read_suite_manifest(root: &Path) -> Result<SuiteManifest, SuiteError> {
    let manifest_path = root.join("corpus.toml");
    let text = fs::read_to_string(&manifest_path).map_err(|error| {
        SuiteError::with_status(
            exit_status::NO_INPUT,
            format!("cannot read {}: {error}", manifest_path.display()),
        )
    })?;
    let suite: SuiteManifest = parse_toml(&text, &format!("invalid {}", manifest_path.display()))?;
    if suite.version != 1 {
        return Err(format!("unsupported corpus.toml version {}", suite.version).into());
    }
    Ok(suite)
}

/// Ensure `target` is declared in `corpus.toml` or is a known compiler/emitter target.
fn validate_suite_target_name(
    suite_targets: &BTreeMap<String, SuiteTarget>,
    target: &str,
) -> Result<(), SuiteError> {
    if !manifest::is_valid_suite_target(suite_targets, target) {
        return Err(SuiteError::with_status(
            exit_status::USAGE,
            format!("suite has no [targets.{target}] recipe"),
        ));
    }
    Ok(())
}

/// Discover every case in `suite` once into target-independent `CaseSpec` records and validate
/// domain/category tags.
fn collect_suite_specs(root: &Path, suite: SuiteManifest) -> Result<DiscoveredSpecs, SuiteError> {
    let manifest_path = root.join("corpus.toml");
    let expectations = suite.expectations;
    for (group, targets) in &expectations {
        for (name, expectation) in targets {
            if name != "roundtrip" || expectation.outcome != "not-applicable" {
                return Err(format!(
                    "suite expectation {group}.{name} may only declare outcome = \"not-applicable\" for roundtrip"
                )
                .into());
            }
        }
    }
    let roots = resolve_suite_roots(root, suite.roots)?;
    // `cases_dir` is trusted suite configuration, like `[roots]`: it may traverse
    // upwards (`../../corpus/behavior`) so a suite can serve a case container that
    // lives outside the suite directory, with no generated copies. Only absolute
    // paths are refused, keeping a suite portable; a case's own `input` inside a
    // manifest still goes through the strict `relative_path` check.
    if suite.cases_dir.is_absolute() {
        return Err(format!(
            "cases_dir must stay relative: {}",
            suite.cases_dir.display()
        )
        .into());
    }
    let cases_root = root.join(&suite.cases_dir);
    if !cases_root.is_dir() {
        return Err(format!("cases directory is missing: {}", cases_root.display()).into());
    }
    let mut case_paths = Vec::new();
    if suite.cases.is_empty() {
        find_cases(&cases_root, &mut case_paths)?;
    } else {
        for case in &suite.cases {
            case_paths.push(listed_case(&cases_root, case)?);
        }
    }
    // Directory order is filesystem order; sorting by path makes both the case
    // list and the JSONL stream deterministic across machines and runs.
    order_case_paths(
        &mut case_paths,
        std::env::var_os("FABER_CORPUS_REVERSE").as_deref() == Some(std::ffi::OsStr::new("1")),
    );
    if case_paths.is_empty() {
        return Err(format!("no cases under {}", cases_root.display()).into());
    }
    let overlay = CaseOverlay {
        frontmatter_categories: !suite.domains.is_empty(),
        group: suite.group.clone(),
    };
    let mut specs = case_paths
        .iter()
        .map(|path| load_case_spec(path, &cases_root, &roots, &overlay))
        .collect::<Result<Vec<_>, _>>()?;
    let domains = selection::DomainTable::from_manifest(suite.domains)
        .map_err(|message| format!("invalid {}: {message}", manifest_path.display()))?;
    // Product packages have no corpus frontmatter, so their categories are
    // checked here against the table rather than by tag_cases.
    for (case_id, category) in &suite.product_categories {
        if !domains
            .as_ref()
            .is_some_and(|table| table.has_category(category))
        {
            return Err(format!(
                "invalid {}: product_categories {case_id}: category {category:?} is in no domain",
                manifest_path.display()
            )
            .into());
        }
    }
    for spec in &mut specs {
        selection::DomainTable::tag_case_fields(
            domains.as_ref(),
            &spec.id,
            spec.category.as_deref(),
            &mut spec.domain,
        )?;
    }
    Ok(DiscoveredSpecs {
        targets: suite.targets,
        embedded_only: suite.embedded_only,
        group: suite.group,
        expectations,
        specs,
        domains,
    })
}

// Opt-in ordering for paired corpus measurements; the default remains deterministic ascending.
fn order_case_paths(paths: &mut [PathBuf], reverse: bool) {
    paths.sort();
    if reverse {
        paths.reverse();
    }
}

fn discover_suite(root: &Path, target: &str) -> Result<DiscoveredSuite, SuiteError> {
    let suite = read_suite_manifest(root)?;
    // A target neither the suite nor the harness's standard set can serve is a
    // bad invocation of a valid suite, found before any case is read. The
    // built-in executors (`interpreter`, `clif-jit`) need no recipe; a standard
    // target the suite declares no table for resolves to a harness default
    // recipe later in this load (targets are invocation-scoped, not
    // suite-scoped, so a suite need not pin the target list it runs on).
    validate_suite_target_name(&suite.targets, target)?;
    let discovered = collect_suite_specs(root, suite)?;
    let suite_group = discovered.group.as_deref();
    let cases = discovered
        .specs
        .into_iter()
        .map(|spec| {
            Ok(resolve_case(
                spec,
                target,
                &discovered.expectations,
                suite_group,
            )?)
        })
        .collect::<Result<Vec<_>, SuiteError>>()?;
    Ok(DiscoveredSuite {
        targets: discovered.targets,
        embedded_only: discovered.embedded_only,
        cases,
        domains: discovered.domains,
    })
}

/// Load a corpus suite manifest, discover its cases, and resolve target recipes under `profile`.
/// A missing runtime tool uses `UNAVAILABLE`; invalid versions, manifests, cases, domains, or
/// missing runtime directories use `CONFIG` (see `discover_suite` for the discovery half).
fn load_suite_with_profile(
    root: &Path,
    target: &str,
    profile: standard_targets::RecipeProfile,
) -> Result<LoadedSuite, SuiteError> {
    let DiscoveredSuite {
        targets: suite_targets,
        embedded_only: suite_embedded_only,
        cases,
        domains,
    } = discover_suite(root, target)?;
    // A suite table overrides the harness default whole (no field merge); the
    // default exists so a suite need not duplicate recipes for standard
    // targets. `interpreter` and `clif-jit` stay recipe-less built-in executors.
    let suite_recipe = suite_targets.get(target);
    // A recipe from the harness defaults is not a suite configuration: an
    // embedded_only suite may still substitute the embedded runtime for it.
    let from_default = !matches!(target, "interpreter" | "clif-jit") && suite_recipe.is_none();
    let recipe = if matches!(target, "interpreter" | "clif-jit") {
        None
    } else {
        match suite_recipe {
            Some(recipe) => Some(recipe.clone()),
            None => match standard_targets::default_recipe(target, profile)?
                .or_else(|| standard_targets::opt_in_recipe(target, profile))
            {
                Some(recipe) => Some(recipe),
                None => {
                    return Err(SuiteError::with_status(
                        exit_status::USAGE,
                        format!("suite has no [targets.{target}] recipe"),
                    ));
                }
            },
        }
    };
    let recipe = if let Some(mut recipe) = recipe {
        // Interpreter requirements belong to target recipes, including when a suite supplies an
        // execution override for a standard target.
        recipe.interpreter_requirement = package::target_recipe::interpreter_requirement(target);
        if let Some(runtime_tool) = recipe.runtime_tool.as_deref() {
            standard_targets::require_runtime_tool(runtime_tool)
                .map_err(|message| SuiteError::with_status(exit_status::UNAVAILABLE, message))?;
        }
        // An embedded_only suite runs the workspace Rust lanes against the runtime
        // compiled into this binary (a self-contained checkout): it must not
        // also name a runtime path, and the embedded one must actually exist.
        // Product-mode Rust recipes delegate runtime resolution to `faber-emit-rust`.
        let needs_rust_runtime = matches!(target, "rust" | "canonical") && !recipe.product;
        if needs_rust_runtime && suite_embedded_only {
            if recipe.runtime.is_some() && !from_default {
                return Err(format!(
                    "embedded_only suite must not set [targets.{target}] runtime in corpus.toml"
                )
                .into());
            }
            let path = package::embedded_runtime_root()
                .ok_or_else(|| {
                    SuiteError::with_status(
                        exit_status::UNAVAILABLE,
                        format!(
                        "embedded_only {target} target requires an embedded runtime, which is unavailable"
                    ),
                    )
                })?
                .join("runtime/rust");
            if !path.join("Cargo.toml").is_file() {
                return Err(format!(
                    "embedded_only embedded runtime is missing Cargo.toml: {}",
                    path.display()
                )
                .into());
            }
            recipe.runtime = Some(path);
        } else {
            // The workspace Rust lanes link every member against this runtime crate, so
            // it must be present now: a missing runtime is a configuration
            // error before any case runs, not a per-case build failure.
            if needs_rust_runtime && recipe.runtime.is_none() {
                return Err(format!(
                    "{target} target requires [targets.{target}] runtime in corpus.toml"
                )
                .into());
            }
            if let Some(configured) = recipe.runtime.as_deref() {
                let path = if configured.is_absolute() {
                    configured.to_path_buf()
                } else {
                    root.join(configured)
                };
                if !path.is_dir() {
                    return Err(format!("target runtime is missing: {}", path.display()).into());
                }
                if needs_rust_runtime && !path.join("Cargo.toml").is_file() {
                    return Err(format!("Rust runtime crate is missing: {}", path.display()).into());
                }
                recipe.runtime = Some(path.canonicalize().map_err(|error| {
                    SuiteError::with_status(
                        exit_status::NO_INPUT,
                        format!("cannot resolve target runtime {}: {error}", path.display()),
                    )
                })?);
            }
        }
        Some(recipe)
    } else {
        None
    };
    Ok(LoadedSuite {
        cases,
        recipe,
        from_default,
        domains,
    })
}

/// Resolve the suite's `[roots]` table into canonicalized directories. Names
/// are restricted to letters, digits, `-` and `_` so a root name stays a
/// plain identifier a case pins, never a path fragment. Each path — relative
/// to the suite root or absolute — must exist and be a directory, else the
/// suite fails closed before any case runs.
fn resolve_suite_roots(
    suite_root: &Path,
    configured: BTreeMap<String, PathBuf>,
) -> Result<BTreeMap<String, PathBuf>, String> {
    configured
        .into_iter()
        .map(|(name, path)| {
            if name.is_empty()
                || !name
                    .chars()
                    .all(|ch| ch.is_ascii_alphanumeric() || ch == '-' || ch == '_')
            {
                return Err(format!("invalid suite input root name {name:?}"));
            }
            let candidate = if path.is_absolute() {
                path
            } else {
                suite_root.join(path)
            };
            let resolved = candidate.canonicalize().map_err(|error| {
                format!(
                    "cannot resolve suite input root {}: {error}",
                    candidate.display()
                )
            })?;
            if !resolved.is_dir() {
                return Err(format!(
                    "suite input root is not a directory: {}",
                    resolved.display()
                ));
            }
            Ok((name, resolved))
        })
        .collect()
}

/// Where a suite's lanes build: `<CARGO_TARGET_DIR>/corpus/<suite path in repo>`, or
/// `<repo>/target/corpus/...` when Cargo's target directory is not configured. A suite outside
/// any Git checkout builds under the Faber cache instead (`<cache>/corpus/<absolute suite path>`).
/// Each lane takes its own subdirectory of the returned path.
pub(crate) fn suite_workspace(suite: &Path) -> PathBuf {
    let suite = fs::canonicalize(suite).unwrap_or_else(|_| suite.to_path_buf());
    if let Some(repo) = suite.ancestors().find(|dir| dir.join(".git").exists()) {
        let relative = suite.strip_prefix(repo).unwrap_or(Path::new(""));
        let target_dir = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| repo.join("target"));
        return target_dir.join("corpus").join(relative);
    }
    let relative: PathBuf = suite
        .components()
        .filter(|component| matches!(component, Component::Normal(_)))
        .collect();
    faber_cli_core::package::cache_dir()
        .join("corpus")
        .join(relative)
}

/// Collect the case paths under `dir`: a `case.toml` is a directory case, a directory holding a
/// `faber.toml` (and no `case.toml`) is a package case, and any other `.fab` file is a single-file
/// case. A case directory is not descended into; any other directory is recursed into. A stray `.expected` outside a case directory is an error: a
/// sidecar the loader would otherwise silently ignore is surfaced instead.
fn find_cases(dir: &Path, cases: &mut Vec<PathBuf>) -> Result<(), SuiteError> {
    let marker = dir.join(CASE_MANIFEST);
    if marker.is_file() {
        cases.push(marker);
        return Ok(());
    }
    if dir.join(PACKAGE_MANIFEST).is_file() {
        cases.push(dir.to_path_buf());
        return Ok(());
    }
    let unreadable = |message: String| SuiteError::with_status(exit_status::NO_INPUT, message);
    for entry in directory_entries(dir)
        .map_err(|error| unreadable(format!("cannot read {}: {error}", dir.display())))?
    {
        let file_type = entry
            .file_type()
            .map_err(|error| unreadable(format!("cannot read case type: {error}")))?;
        let path = entry.path();
        if file_type.is_dir() {
            find_cases(&path, cases)?;
        } else if file_type.is_file() {
            match path.extension().and_then(|ext| ext.to_str()) {
                Some("fab") => cases.push(path),
                Some("expected") => {
                    return Err(format!(
                        "golden outside a case directory: {} (expectations are sections of the .fab file)",
                        path.display()
                    )
                    .into());
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// Load one case from its path: a `case.toml` goes to `parse_case`; a package directory
/// (`package_case_spec`) or any other file (`source_case_spec`) is a self-describing case, which
/// takes the suite's `overlay` before its pin is chosen. I/O errors on a manifest use `NO_INPUT`
/// while parse errors become `CONFIG`. Named-root input resolution inside `parse_case` touches the
/// filesystem.
/// Load one case path into its target-independent `CaseSpec`.
fn load_case_spec(
    path: &Path,
    cases_root: &Path,
    roots: &BTreeMap<String, PathBuf>,
    overlay: &CaseOverlay,
) -> Result<CaseSpec, SuiteError> {
    let mut spec = if path.is_dir() {
        package_case_spec(path, cases_root)?
    } else if path.file_name().is_none_or(|name| name != CASE_MANIFEST) {
        source_case_spec(path, cases_root)?
    } else {
        let text = fs::read_to_string(path).map_err(|error| {
            SuiteError::with_status(
                exit_status::NO_INPUT,
                format!("cannot read {}: {error}", path.display()),
            )
        })?;
        return Ok(manifest_case_spec(&text, path, cases_root, roots)?);
    };
    overlay.apply(&mut spec);
    Ok(spec)
}

#[cfg(test)]
fn load_case(
    path: &Path,
    cases_root: &Path,
    target: &str,
    roots: &BTreeMap<String, PathBuf>,
    expectations: &BTreeMap<String, BTreeMap<String, GroupExpectation>>,
    overlay: &CaseOverlay,
    suite_group: Option<&str>,
) -> Result<Case, SuiteError> {
    let spec = load_case_spec(path, cases_root, roots, overlay)?;
    Ok(resolve_case(spec, target, expectations, suite_group)?)
}

/// A case's id: its path relative to `cases_root`, with `/` separators.
fn case_id(path: &Path, cases_root: &Path) -> Result<String, String> {
    Ok(path
        .strip_prefix(cases_root)
        .map_err(|_| {
            format!(
                "{} is not inside the cases root {}",
                path.display(),
                cases_root.display()
            )
        })?
        .to_string_lossy()
        .replace('\\', "/"))
}

/// The spec of a single-file case: the `.fab` file at `source_path`, beneath `cases_root`, is the
/// case. Its working directory is its parent, and its `[case]` header and sections supply
/// everything a `case.toml` would.
///
/// # Errors
///
/// Returns a message for an unreadable or unsplittable file or an invalid `[case]` table (unknown
/// keys included). No program is run.
fn source_case_spec(source_path: &Path, cases_root: &Path) -> Result<CaseSpec, String> {
    let id = case_id(source_path, cases_root)?;
    let dir = source_path
        .parent()
        .ok_or_else(|| format!("{id}: {} has no parent directory", source_path.display()))?
        .to_path_buf();
    let sections = read_input_sections(source_path).map_err(|error| format!("{id}: {error}"))?;
    single_file_spec(id, source_path.to_path_buf(), dir, sections)
}

/// A single-file case resolved for `target` with no suite overlay.
#[cfg(test)]
fn parse_source_case(
    source_path: &Path,
    cases_root: &Path,
    target: &str,
    _expectations: &BTreeMap<String, BTreeMap<String, TargetExpectation>>,
) -> Result<Case, String> {
    resolve_case(
        source_case_spec(source_path, cases_root)?,
        target,
        &BTreeMap::new(),
        None,
    )
}

/// The spec of a package case: the directory `package`, beneath `cases_root`, holds a
/// `faber.toml` and is the case's input and working directory. Its entry unit's `[case]` header and
/// sections supply everything a `case.toml` would. A package directory that carries a
/// `case.toml` is loaded as a manifest case instead, both here and for a bare input
/// (`single_case`).
///
/// # Errors
///
/// Returns a classified diagnostic when the entry unit cannot be discovered, and a message for an
/// unreadable entry or an invalid `[case]` table.
fn package_case_spec(package: &Path, cases_root: &Path) -> Result<CaseSpec, SuiteError> {
    let id = case_id(package, cases_root)?;
    let sections = read_input_sections(&discover_entry(package)?)?;
    Ok(single_file_spec(
        id,
        package.to_path_buf(),
        package.to_path_buf(),
        sections,
    )?)
}

/// Suite metadata overlaid on self-describing cases: group and frontmatter category only.
struct CaseOverlay {
    frontmatter_categories: bool,
    group: Option<String>,
}

impl CaseOverlay {
    /// Fill suite metadata without reading or applying target outcomes.
    fn apply(&self, spec: &mut CaseSpec) {
        if spec.group.is_none() {
            spec.group.clone_from(&self.group);
        }
        if self.frontmatter_categories && spec.category.is_none() {
            spec.category = spec.frontmatter_category.take();
        }
    }
}

/// Resolve one entry of a suite's explicit `cases` list to the path `load_case` expects.
fn listed_case(cases_root: &Path, case: &Path) -> Result<PathBuf, String> {
    if case.is_absolute() {
        return Err(format!(
            "listed case must stay relative: {}",
            case.display()
        ));
    }
    let path = cases_root.join(case);
    if path.join(CASE_MANIFEST).is_file() {
        Ok(path.join(CASE_MANIFEST))
    } else if path.join(PACKAGE_MANIFEST).is_file()
        || (path.is_file() && path.extension().is_some_and(|ext| ext == "fab"))
    {
        Ok(path)
    } else {
        Err(format!("listed case is not a case: {}", path.display()))
    }
}

/// Resolve one `case.toml` for `target`, using an absolute `manifest_path` beneath `cases_root`.
///
/// Pin precedence is case target, case runner fallback for `clif-jit`, group target, then group
/// runner fallback (see `resolve_case`). `roots` must already contain canonical directories from
/// `resolve_suite_roots`. Rooted inputs are canonicalized and containment-checked; ordinary inputs
/// are joined lexically. The input's stream sections supply stdin and the stdout/stderr oracles.
///
/// # Errors
///
/// Returns a message for invalid TOML/version/path context (a removed file-path key such as
/// `stdout` is an unknown key), unknown or escaping rooted inputs, absent target pins, unsupported
/// outcomes/phases/oracles, or zero timeouts. No diagnostics are printed and no program is run.
/// Most files need not exist yet; rooted inputs must resolve now. The completed `Case` carries one
/// pin and its timeout; category/domain agreement is checked separately by
/// `DomainTable::tag_cases`.
/// Parse one `case.toml` into a target-independent `CaseSpec`.
fn manifest_case_spec(
    text: &str,
    manifest_path: &Path,
    cases_root: &Path,
    roots: &BTreeMap<String, PathBuf>,
) -> Result<CaseSpec, String> {
    let mut manifest: CaseManifest =
        parse_toml(text, &format!("invalid {}", manifest_path.display()))?;
    if manifest.version != 1 {
        return Err(format!(
            "unsupported case.toml version {} in {}",
            manifest.version,
            manifest_path.display()
        ));
    }
    let manifest_dir = manifest_path
        .parent()
        .ok_or_else(|| format!("{} has no parent directory", manifest_path.display()))?;
    let default_id = manifest_dir
        .strip_prefix(cases_root)
        .map_err(|_| {
            format!(
                "{} is not inside the cases root {}",
                manifest_path.display(),
                cases_root.display()
            )
        })?
        .to_string_lossy()
        .replace('\\', "/");
    let id = manifest.id.take().unwrap_or(default_id);
    let rooted = manifest.input_root.is_some();
    let input = if let Some(root_name) = manifest.input_root.as_deref() {
        // A rooted input may point anywhere inside the named root, including
        // through symlinks: canonicalize first, then require the resolved path
        // to stay under the canonical root, so `..` or a link cannot smuggle a
        // case input outside the suite's declared inputs.
        let input_root = roots
            .get(root_name)
            .ok_or_else(|| format!("{id}: unknown suite input root {root_name:?}"))?;
        let relative = relative_path(Path::new("."), &manifest.input)?;
        let candidate = input_root.join(relative);
        let resolved = candidate.canonicalize().map_err(|error| {
            format!(
                "{id}: cannot resolve input {}: {error}",
                candidate.display()
            )
        })?;
        if !resolved.starts_with(input_root) {
            return Err(format!("{id}: input escapes suite root {root_name:?}"));
        }
        resolved
    } else {
        relative_path(manifest_dir, &manifest.input)?
    };
    let dir = if rooted {
        // A rooted input is not stored next to its manifest (the corpus tree
        // and the sources live apart), so its own directory — the package's
        // for a package input — is the working directory the program sees.
        if input.is_dir() {
            input.clone()
        } else {
            input
                .parent()
                .ok_or_else(|| format!("{id}: input has no parent: {}", input.display()))?
                .to_path_buf()
        }
    } else {
        manifest_dir.to_path_buf()
    };
    let unit = section_unit(&input).map_err(|error| format!("{id}: {error}"))?;
    let sections = read_input_sections(&unit).map_err(|error| format!("{id}: {error}"))?;
    let (diagnostics, bound_target, needs_device_only) =
        if let Some(text) = sections.header.as_deref() {
            let table: toml::Table = toml::from_str(text)
                .map_err(|error| format!("{id}: invalid input header: {error}"))?;
            (
                header_diagnostics(&table)?,
                frontmatter_build_target(&table),
                frontmatter_needs_device(&table),
            )
        } else {
            (Vec::new(), None, false)
        };
    Ok(CaseSpec {
        id,
        input,
        dir,
        rooted,
        single_file: false,
        group: manifest.group.take(),
        category: manifest.category.take(),
        domain: manifest.domain.take(),
        args: manifest.args,
        expect: manifest.expect.take(),
        targets: manifest
            .targets
            .into_iter()
            .map(|(name, options)| (name, options.into()))
            .collect(),
        diagnostics,
        bound_target,
        needs_device_only,
        frontmatter_category: None,
        sections,
    })
}

#[cfg(test)]
fn parse_case(
    text: &str,
    manifest_path: &Path,
    cases_root: &Path,
    target: &str,
    roots: &BTreeMap<String, PathBuf>,
    expectations: &BTreeMap<String, BTreeMap<String, GroupExpectation>>,
    suite_group: Option<&str>,
) -> Result<Case, String> {
    let spec = manifest_case_spec(text, manifest_path, cases_root, roots)?;
    resolve_case(spec, target, expectations, suite_group)
}

/// Resolve invocation options, then construct the applicable output or diagnostic oracle.
fn resolve_case(
    spec: CaseSpec,
    target: &str,
    expectations: &BTreeMap<String, BTreeMap<String, GroupExpectation>>,
    suite_group: Option<&str>,
) -> Result<Case, String> {
    let CaseSpec {
        id,
        input,
        dir,
        rooted: _,
        single_file,
        group,
        category,
        domain,
        args,
        expect: base_expect,
        mut targets,
        diagnostics,
        bound_target,
        needs_device_only,
        frontmatter_category: _,
        sections,
    } = spec;
    // Validate every declared target, including targets other than the selected one.
    for (name, pin) in &mut targets {
        if pin.accepts && pin.rejects {
            return Err(format!("{id}: {name} accepts conflicts with diagnostics"));
        }
        if pin.rejects {
            if pin.reject_tokens.is_empty() {
                return Err(format!("{id}: {name} diagnostics must be non-empty"));
            }
            let mut tokens = Vec::new();
            for token in &pin.reject_tokens {
                push_diagnostic_token(&mut tokens, token, "diagnostics entries")?;
            }
            pin.reject_tokens = tokens;
        }
    }
    // Resolve target-specific invocation options and any backend-specific oracle.
    let target_pin = targets.remove(target);
    let interpreter_pin = (target != "interpreter")
        .then(|| targets.remove("interpreter"))
        .flatten();
    let inherited_clif_pin = target == "clif-jit" && target_pin.is_none();
    let mut expectation = target_pin.unwrap_or_else(|| {
        if inherited_clif_pin {
            interpreter_pin
                .clone()
                .unwrap_or_else(TargetExpectation::pass)
        } else {
            TargetExpectation::pass()
        }
    });
    if inherited_clif_pin {
        // Invocation settings may be inherited, but an oracle is specific to its target.
        expectation.expect = None;
        expectation.accepts = false;
        expectation.rejects = false;
        expectation.reject_tokens.clear();
        if expectation.engine.as_deref() == Some("cpu") {
            expectation.engine = None;
            expectation.threads = None;
        }
    }
    if manifest::inherits_cpu_engine_from_interpreter(target)
        && let Some(mut interpreter_pin) = interpreter_pin
        && interpreter_pin.engine.as_deref() == Some("cpu")
    {
        expectation.engine.get_or_insert_with(|| "cpu".to_owned());
        if expectation.threads.is_none() {
            expectation.threads = interpreter_pin.threads.take();
        }
    }
    if ((!diagnostics.is_empty() && !expectation.accepts) || expectation.rejects)
        && expectation.expect.is_some()
    {
        return Err(format!(
            "{id}: target-specific expectation conflicts with diagnostics"
        ));
    }
    let target_rejects = expectation.rejects;
    if expectation.rejects {
        expectation.outcome = Outcome::Rejects;
    } else if expectation.accepts {
        expectation.outcome = Outcome::Pass;
        expectation.rejects = false;
        expectation.reject_tokens.clear();
    } else if !diagnostics.is_empty() {
        expectation.outcome = Outcome::Rejects;
        expectation.rejects = true;
        expectation.reject_tokens = diagnostics.clone();
    }
    if let Some(bound_target) = bound_target.as_deref()
        && corpus_binding_target(bound_target) != corpus_binding_target(target)
    {
        expectation.outcome = Outcome::NotApplicable;
        expectation.reason = Some(format!(
            "case declares build target `{bound_target}`, not `{target}`"
        ));
        expectation.rejects = false;
        expectation.reject_tokens.clear();
    }
    let group_name = group.as_deref().or(suite_group);
    if target == "roundtrip"
        && let Some(group_expectation) = group_name
            .and_then(|name| expectations.get(name))
            .and_then(|targets| targets.get(target))
    {
        expectation.outcome = Outcome::NotApplicable;
        expectation.reason.clone_from(&group_expectation.reason);
        expectation.group_declared_noop = true;
    }
    if target == "canonical" && !expectation.rejects {
        expectation.phase = Some("run".to_owned());
    }
    if expectation.device_mode.is_some() && !runs_program_in_memory(target) {
        return Err(format!(
            "{id}: device_mode is supported only by the runner and clif-jit targets"
        ));
    }
    match (expectation.engine.as_deref(), expectation.threads.take()) {
        (Some("cpu"), explicit) => {
            let threads = explicit.unwrap_or_else(|| DEFAULT_CPU_THREADS.to_vec());
            if threads.is_empty() || threads.contains(&0) {
                return Err(format!(
                    "{id}: CPU thread counts must be positive and non-empty"
                ));
            }
            let mut unique = threads.clone();
            unique.sort_unstable();
            unique.dedup();
            if unique.len() != threads.len() {
                return Err(format!(
                    "{id}: CPU thread counts must not contain duplicates"
                ));
            }
            expectation.threads = Some(threads);
        }
        (Some(engine), _) => {
            return Err(format!(
                "{id}: unsupported target engine {engine:?}; expected \"cpu\""
            ));
        }
        (None, Some(_)) => {
            return Err(format!("{id}: threads requires engine = \"cpu\""));
        }
        (None, None) => {}
    }
    if expectation.threads.is_some()
        && matches!(
            target,
            "clif-jit" | "rust" | "canonical" | "roundtrip" | "mir"
        )
    {
        return Err(format!(
            "{id}: CPU thread sweeps are not supported by the {target} target"
        ));
    }
    let mut base_values = expectation
        .expect
        .take()
        .or(base_expect)
        .unwrap_or_default();
    // A target diagnostic replaces the shared runtime oracle, including its stderr fragments.
    // Keep file oracles for argument validation even though a refusal will not execute them.
    if target_rejects {
        base_values.stderr_contains.clear();
    }
    let mut file_oracles = base_values.files.clone().unwrap_or_default();
    validate_file_oracles(&id, &mut file_oracles)?;
    let case_args = expectation.args.clone().unwrap_or(args);
    validate_file_arguments(&id, &case_args, &file_oracles)?;
    let implicit_library = single_file
        && base_values.exit.is_none()
        && !base_values.exit_nonzero.unwrap_or(false)
        && sections.stdout.is_none()
        && sections.stderr.is_none()
        && base_values.stdout_contains.is_none()
        && base_values.stderr_contains.is_empty()
        && file_oracles.is_empty()
        && case_args.is_empty()
        && sections.stdin.is_none();
    let expect = Some(Expected {
        exit: base_values.exit.unwrap_or(0),
        exit_nonzero: base_values.exit_nonzero.unwrap_or(false),
        stdout: sections.stdout,
        stderr: sections.stderr,
        stdout_contains: base_values.stdout_contains,
        stderr_contains: base_values.stderr_contains,
        check_only: base_values.check_only.unwrap_or(false),
    });
    if !single_file
        && !matches!(target, "roundtrip" | "mir")
        && !expectation.rejects
        && expect.as_ref().is_some_and(|item| {
            item.stdout.is_none()
                && item.stderr.is_none()
                && item.stdout_contains.is_none()
                && item.stderr_contains.is_empty()
                && file_oracles.is_empty()
                && !item.check_only
        })
    {
        return Err(format!(
            "{id}: execution pass without output assertions must set expect.check_only = true"
        ));
    }
    // A case's `+++ faber test` section runs with `faber test` on the Cranelift JIT, after the
    // lane's own judgement of the program's output. A refused case can never reach its tests, so
    // a shared or runner-target reject oracle beside a test section is malformed. A refusal
    // on another target leaves the runner responsible for the tests.
    if sections.has_tests
        && (!diagnostics.is_empty()
            || (target_rejects && matches!(target, "clif-jit" | "interpreter")))
    {
        return Err(format!(
            "{id}: a case refused by its reject oracle cannot carry a +++ faber test section: its tests could never run"
        ));
    }
    let mut expectation = expectation;
    if sections.test_only
        && !matches!(target, "interpreter" | "clif-jit")
        && expectation.outcome.judged().is_some()
    {
        expectation.outcome = Outcome::NotApplicable;
        expectation.reason = Some(
            "test-only case: its tests run on the clif-jit and interpreter targets".to_owned(),
        );
    }
    let timeout = match expectation.timeout_secs {
        Some(0) => {
            // A zero bound would kill every child immediately; refuse it at
            // load rather than fail every case mystifyingly at run time.
            return Err(format!(
                "{id}: target {target}: timeout_secs must be positive"
            ));
        }
        Some(seconds) => Duration::from_secs(seconds),
        None => Duration::from_secs(CASE_TIMEOUT_SECS),
    };
    Ok(Case {
        id,
        category,
        domain,
        dir,
        input,
        args: case_args,
        file_oracles,
        stdin: sections.stdin,
        expect,
        target: expectation,
        timeout,
        has_tests: sections.has_tests,
        test_only: sections.test_only,
        needs_device_only,
        implicit_library,
    })
}

/// Targets whose corpus lane runs the case's program in memory through this
/// faber binary: the interpreter (`interpreter`) and the Cranelift JIT
/// (`clif-jit`), which judges the runner's own expectations. Both take
/// runner-shaped pins: a run-phase outcome judged from the run itself.
fn runs_program_in_memory(target: &str) -> bool {
    matches!(target, "interpreter" | "clif-jit")
}

/// Validate SHA-256 file expectations and their relative output paths using membership indexing.
fn validate_file_oracles(id: &str, oracles: &mut [FileOracle]) -> Result<(), String> {
    let mut seen = HashSet::with_capacity(oracles.len());
    for oracle in oracles {
        let path = &oracle.path;
        if path.as_os_str().is_empty()
            || path.file_name().is_none()
            || path.is_absolute()
            || path
                .components()
                .any(|component| !matches!(component, Component::Normal(_)))
        {
            return Err(format!(
                "{id}: file oracle path must be a named relative file path: {}",
                path.display()
            ));
        }
        if !seen.insert(oracle.path.clone()) {
            return Err(format!(
                "{id}: duplicate file oracle path {}",
                oracle.path.display()
            ));
        }
        if oracle.sha256.len() != 64 || !oracle.sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
        {
            return Err(format!(
                "{id}: file oracle SHA-256 for {} must be 64 hexadecimal characters",
                oracle.path.display()
            ));
        }
        oracle.sha256.make_ascii_lowercase();
    }
    Ok(())
}

/// Ensure every file oracle is named by a complete `{file:path}` argument, and reject dangling
/// or malformed file-argument placeholders before execution using membership indexing.
fn validate_file_arguments(
    id: &str,
    args: &[String],
    oracles: &[FileOracle],
) -> Result<(), String> {
    let oracle_paths: HashSet<&Path> = oracles.iter().map(|oracle| oracle.path.as_path()).collect();
    let mut referenced_placeholders = HashSet::with_capacity(oracles.len());
    for arg in args {
        if arg.contains("{file:") {
            let Some(path) = arg
                .strip_prefix("{file:")
                .and_then(|value| value.strip_suffix('}'))
            else {
                return Err(format!("{id}: malformed file argument placeholder {arg:?}"));
            };
            if !oracle_paths.contains(Path::new(path)) {
                return Err(format!(
                    "{id}: file argument {arg:?} has no matching [expect].files oracle"
                ));
            }
            referenced_placeholders.insert(arg.as_str());
        }
    }
    for oracle in oracles {
        let placeholder = file_argument(oracle);
        if !referenced_placeholders.contains(placeholder.as_str()) {
            return Err(format!(
                "{id}: file oracle {} needs matching argument {placeholder:?}",
                oracle.path.display()
            ));
        }
    }
    Ok(())
}

/// The argument token that asks the runner to pass this output file's absolute path.
fn file_argument(oracle: &FileOracle) -> String {
    format!("{{file:{}}}", oracle.path.display())
}

/// Join `path` to `root` after rejecting absolute paths and components other than normal names
/// or `.`. `root` itself is trusted and need not be inside the suite. This is a lexical check:
/// it neither accesses the filesystem nor rejects symlinks that resolve outside the root. Named
/// input roots add a separate canonical containment check in `parse_case`.
///
/// # Errors
///
/// Returns a message for forbidden components, including `..`, platform prefixes, and roots.
fn relative_path(root: &Path, path: &Path) -> Result<PathBuf, String> {
    if path.is_absolute()
        || path
            .components()
            .any(|part| !matches!(part, Component::Normal(_) | Component::CurDir))
    {
        return Err(format!("case path must stay relative: {}", path.display()));
    }
    Ok(root.join(path))
}

pub(crate) fn thread_outputs_disagree(left: &Output, right: &Output) -> bool {
    left.status.success() != right.status.success()
        || left.status.code() != right.status.code()
        || left.stdout != right.stdout
        || without_engine_route_lines(&left.stderr) != without_engine_route_lines(&right.stderr)
}

/// Insert the CLI override before any program arguments, preserving each child's manifest fallback
/// when no explicit home was supplied.
pub(crate) fn append_library_home_args(args: &mut Vec<String>, library_home: Option<&Path>) {
    if let Some(home) = library_home {
        let index = args
            .iter()
            .position(|arg| arg == "--")
            .unwrap_or(args.len());
        args.splice(
            index..index,
            ["--library-home".to_owned(), home.display().to_string()],
        );
    }
}

/// Arguments after the `faber` executable for one runner-target case.
///
/// The runner forwards a case's optional `[targets.interpreter].device_mode` to compiler invocations.
/// A CPU engine pin instead selects `--device cpu --threads N` for each configured count.
#[cfg(test)]
fn runner_run_args(case: &Case) -> Vec<String> {
    runner_run_args_with_output_dir(case, None)
}

/// Arguments after the `faber` executable for probing whether a `check_only` case lacks an entry
/// function using the default `run` engine (`clif-jit`).
fn library_probe_run_args(case: &Case) -> Vec<String> {
    let mut args = vec!["run".to_owned()];
    append_device_mode_args(&mut args, case);
    args.push(case.input.display().to_string());
    if !case.args.is_empty() {
        args.push("--".to_owned());
        args.extend(program_args(case, None));
    }
    args
}

#[cfg(test)]
fn runner_run_args_with_output_dir(case: &Case, output_dir: Option<&Path>) -> Vec<String> {
    runner_run_args_for_threads(
        case,
        output_dir,
        case.target
            .threads
            .as_ref()
            .and_then(|items| items.first())
            .copied(),
    )
}

fn runner_run_args_for_threads(
    case: &Case,
    output_dir: Option<&Path>,
    threads: Option<u32>,
) -> Vec<String> {
    let mut args = vec!["run".to_owned(), "--device".to_owned()];
    if let Some(threads) = threads {
        args.push("cpu".to_owned());
        args.push("--threads".to_owned());
        args.push(threads.to_string());
    } else {
        args.push("interpreter".to_owned());
    }
    append_device_mode_args(&mut args, case);
    args.push(case.input.display().to_string());
    if !case.args.is_empty() {
        args.push("--".to_owned());
        args.extend(program_args(case, output_dir));
    }
    args
}

/// The case's program arguments with every `{file:<path>}` oracle placeholder resolved inside
/// `output_dir`. Without a directory, or for an argument that names no oracle, the argument is
/// passed through unchanged. Every lane that runs the program builds its argv from this.
pub(crate) fn program_args(case: &Case, output_dir: Option<&Path>) -> Vec<String> {
    resolve_program_args(&case.args, &case.file_oracles, output_dir)
}

/// Resolve `{file:<path>}` oracle placeholders inside `output_dir` using an indexed lookup map.
fn resolve_program_args(
    args: &[String],
    oracles: &[FileOracle],
    output_dir: Option<&Path>,
) -> Vec<String> {
    let Some(directory) = output_dir else {
        return args.to_vec();
    };
    if oracles.is_empty() {
        return args.to_vec();
    }
    let oracle_args: HashMap<String, &Path> = oracles
        .iter()
        .map(|oracle| (file_argument(oracle), oracle.path.as_path()))
        .collect();
    args.iter()
        .map(|arg| {
            oracle_args
                .get(arg)
                .map(|path| directory.join(path).display().to_string())
                .unwrap_or_else(|| arg.clone())
        })
        .collect()
}

/// The fresh output directory one run of a case writes its file-oracle outputs into.
///
/// A case without file oracles holds no directory, and its arguments and verdict pass through
/// unchanged. Otherwise `prepare` creates a new temporary directory with every oracle's parent
/// directory in place, `args` resolves the `{file:<path>}` placeholders inside it, and `judge`
/// turns a passing verdict into a failure when an output file is missing or its digest differs.
/// The directory is removed when the value drops, so each run starts from nothing.
pub(crate) struct FileOutputs(Option<tempfile::TempDir>);

impl FileOutputs {
    /// Create the output directory for one run of `case`.
    ///
    /// # Errors
    ///
    /// Returns a case-row reason when the directory or an oracle's parent cannot be created.
    pub(crate) fn prepare(case: &Case) -> Result<Self, String> {
        if case.file_oracles.is_empty() {
            return Ok(Self(None));
        }
        let directory = tempfile::tempdir()
            .map_err(|error| format!("cannot create file-oracle output directory: {error}"))?;
        for oracle in &case.file_oracles {
            if let Some(parent) = directory.path().join(&oracle.path).parent() {
                fs::create_dir_all(parent).map_err(|error| {
                    format!(
                        "cannot prepare file-oracle path {}: {error}",
                        oracle.path.display()
                    )
                })?;
            }
        }
        Ok(Self(Some(directory)))
    }

    /// The output directory, when the case has file oracles.
    pub(crate) fn dir(&self) -> Option<&Path> {
        self.0.as_ref().map(tempfile::TempDir::path)
    }

    /// The case's program arguments with oracle placeholders resolved in this directory.
    pub(crate) fn args(&self, case: &Case) -> Vec<String> {
        program_args(case, self.dir())
    }

    /// Check the written files after a judged run. Only a `pass` is rechecked: a failing or
    /// a failed or refused verdict already says the run did not produce its oracle output.
    pub(crate) fn judge(
        &self,
        case: &Case,
        status: &'static str,
        reason: Option<String>,
    ) -> (&'static str, Option<String>) {
        if status == "pass"
            && let Some(directory) = self.dir()
            && let Some(file_reason) = compare_file_oracles(&case.file_oracles, directory)
        {
            return ("fail", Some(file_reason));
        }
        (status, reason)
    }
}

fn append_device_mode_args(args: &mut Vec<String>, case: &Case) {
    if let Some(mode) = case.target.device_mode {
        args.push("--device-mode".to_owned());
        args.push(match mode {
            faber_cli_core::cli::DeviceMode::Explicit => "explicit".to_owned(),
            faber_cli_core::cli::DeviceMode::Eligible => "eligible".to_owned(),
        });
    }
}

/// Execute one case through a `faber run --device interpreter` child and judge it.
///
/// Opens stdin before launching the child with `Case::dir` as cwd and the run bound; an unreadable
/// stdin fixture produces a `fail` row, not a suite-load error. Not-applicable pins skip
/// fixture reads and execution. A `check_only` no-entry refusal may take the library-shaped
/// check/lower detour. Completed children carry replay argv and cwd; early fixture/child errors
/// use `case_error` and do not carry a command. The fallback records its command/exit separately,
/// and its time is included in `compare`, not `run`. This returns a JSON value without printing
/// or exiting; rejected pins are relabelled after known-failure judging.
#[allow(dead_code)]
fn run_case(case: &Case, faber: &Path) -> Value {
    run_case_with_library_home(case, faber, None)
}

fn run_case_with_library_home(case: &Case, faber: &Path, library_home: Option<&Path>) -> Value {
    let started = Instant::now();
    let Some(outcome) = case.target.outcome.judged() else {
        return json!({
            "schema": 1, "type": "case", "case": case.id, "target": "interpreter",
            "status": "not-applicable", "reason": case.target.reason,
            "timing_ms": {"read": 0.0, "run": 0.0, "compare": 0.0, "total": ms(started)}
        });
    };
    // The test step follows a passing pin only: a known-fail pin judges the program's own
    // pinned failure, and a refused case cannot carry tests (refused at load).
    let run_tests = case.has_tests && matches!(outcome, Judged::Pass);
    if case.test_only && run_tests {
        // A test-only case has no program to run: its tests are the whole case.
        let mut row = json!({
            "schema": 1, "type": "case", "case": case.id, "target": "interpreter",
            "status": "pass", "reason": null, "phase": "test",
        });
        test_section::fold(&mut row, test_section::run(case, faber, library_home));
        row["timing_ms"] = json!({"total": ms(started)});
        return row;
    }
    let reading = Instant::now();
    let expected_stdout = case
        .expect
        .as_ref()
        .and_then(|item| item.stdout.as_ref())
        .map(Fixture::read);
    let expected_stderr = case
        .expect
        .as_ref()
        .and_then(|item| item.stderr.as_ref())
        .map(Fixture::read);
    let thread_counts = case.target.threads.clone().map_or_else(
        || vec![None],
        |counts| counts.into_iter().map(Some).collect(),
    );
    let read_ms = ms(reading);
    let running = Instant::now();
    let mut runs = Vec::with_capacity(thread_counts.len());
    for threads in thread_counts {
        let file_output = match FileOutputs::prepare(case) {
            Ok(outputs) => outputs,
            Err(reason) => return case_error(case, &reason, started),
        };
        let stdin = match stdin_stream(case.stdin.as_ref()) {
            Ok(stream) => stream,
            Err(error) => {
                return case_error(
                    case,
                    &format!("cannot read stdin fixture: {error}"),
                    started,
                );
            }
        };
        let mut run_args = runner_run_args_for_threads(case, file_output.dir(), threads);
        append_library_home_args(&mut run_args, library_home);
        let mut argv = vec![faber.display().to_string()];
        argv.extend(run_args.iter().cloned());
        let mut command = faber_package::cli_command_for(faber);
        command.args(&run_args).current_dir(&case.dir);
        match run_bounded(&mut command, stdin, case.timeout) {
            Ok(output) => runs.push((threads, argv, output, file_output)),
            Err(error) if error.is_timeout() => {
                let count = threads.map_or_else(|| "default".to_owned(), |count| count.to_string());
                let (status, reason) = judge_run_timeout(
                    case,
                    format!("thread count {count}: {}", error.describe("CPU device")),
                );
                return json!({
                    "schema": 1, "type": "case", "case": case.id, "target": "interpreter",
                    "status": status, "phase": "run", "reason": reason,
                    "thread_count": threads,
                    "timing_ms": {"read": read_ms, "run": ms(running), "compare": 0.0, "total": ms(started)}
                });
            }
            Err(error) => {
                let count = threads.map_or_else(|| "default".to_owned(), |count| count.to_string());
                return case_error(
                    case,
                    &format!("thread count {count}: {}", error.describe("interpreter")),
                    started,
                );
            }
        }
    }
    let run_ms = ms(running);
    let (first_threads, argv, output, file_output) = &runs[0];
    let comparing = Instant::now();
    // A library-shaped case has no entry function, so the runner has nothing to
    // start from. Its standard is the runner's equivalent of "it builds": the
    // program checks and lowers to valid MIR, judged from `check --lower`.
    let library = if is_library_shaped(case, &output) {
        let mut lower_args = runner_lower_args(case);
        append_library_home_args(&mut lower_args, library_home);
        let mut lower = faber_package::cli_command_for(faber);
        lower.args(&lower_args).current_dir(&case.dir);
        Some(match run_bounded(&mut lower, Stdio::null(), case.timeout) {
            Ok(lowered) => (lower_args, lowered),
            Err(error) => return case_error(case, &error.describe("interpreter"), started),
        })
    } else {
        None
    };
    let (mut status, mut reason, refusal) = match (&library, outcome) {
        (Some((_, lowered)), Judged::Pass) => {
            let (status, reason) = judge_lower_pass(lowered);
            (status, reason, None)
        }
        (Some((_, lowered)), Judged::Rejects) => {
            judge_case_output(case, expected_stdout.as_ref(), lowered)
        }
        (None, Judged::Pass) => {
            let (status, reason) = judge_pass(
                case,
                expected_stdout.as_ref(),
                expected_stderr.as_ref(),
                &output,
            );
            (status, reason, None)
        }
        (None, Judged::Rejects) => judge_case_output(case, expected_stdout.as_ref(), &output),
    };
    let mut failure_threads = *first_threads;
    let (judged, judged_reason) = file_output.judge(case, status, reason);
    status = judged;
    reason = judged_reason;
    if let Some(threads) = first_threads
        && status != "pass"
    {
        reason = Some(format!(
            "thread count {threads}: {}",
            reason.unwrap_or_else(|| "run did not pass".to_owned())
        ));
    }
    for (threads, _, candidate, candidate_files) in runs.iter().skip(1) {
        let Some(threads) = threads else { continue };
        if thread_outputs_disagree(output, candidate) {
            status = "fail";
            failure_threads = Some(*threads);
            reason = Some(format!(
                "thread count {threads} disagrees with thread count {}",
                first_threads.unwrap_or(0)
            ));
            break;
        }
        let (candidate_status, candidate_reason, _candidate_refusal) = match (&library, outcome) {
            (Some((_, lowered)), Judged::Pass) => {
                let (status, reason) = judge_lower_pass(lowered);
                (status, reason, None)
            }
            (Some((_, lowered)), Judged::Rejects) => {
                judge_case_output(case, expected_stdout.as_ref(), lowered)
            }
            (None, Judged::Pass) => {
                let (status, reason) = judge_pass(
                    case,
                    expected_stdout.as_ref(),
                    expected_stderr.as_ref(),
                    candidate,
                );
                (status, reason, None)
            }
            (None, Judged::Rejects) => judge_case_output(case, expected_stdout.as_ref(), candidate),
        };
        let (candidate_status, candidate_reason) =
            candidate_files.judge(case, candidate_status, candidate_reason);
        if candidate_status != "pass" {
            status = candidate_status;
            failure_threads = Some(*threads);
            reason = Some(format!(
                "thread count {threads}: {}",
                candidate_reason.unwrap_or_else(|| "run did not pass".to_owned())
            ));
            break;
        }
    }
    let compare_ms = ms(comparing);
    let mut row = json!({
        "schema": 1,
        "type": "case",
        "case": case.id,
        "target": "interpreter",
        "status": status,
        "reason": reason,
        "command": {"argv": argv, "cwd": case.dir},
        "exit": output.status.code(),
        "timing_ms": {"read": read_ms, "run": run_ms, "compare": compare_ms, "total": ms(started)}
    });
    if case.target.threads.is_some() {
        row["thread_count"] = json!(failure_threads);
        row["thread_counts"] = json!(case.target.threads);
    }
    stamp_refusal(&mut row, refusal);
    if let Some((lower_args, lowered)) = &library {
        let mut lower_argv = vec![faber.display().to_string()];
        lower_argv.extend(lower_args.iter().cloned());
        row["phase"] = json!("lower");
        row["lower_command"] = json!({"argv": lower_argv, "cwd": case.dir});
        row["lower_exit"] = json!(lowered.status.code());
    }
    if run_tests {
        test_section::fold(&mut row, test_section::run(case, faber, library_home));
        row["timing_ms"]["total"] = json!(ms(started));
    }
    row
}

/// Arguments after the `faber` executable for the library-shaped standard: check the
/// program and lower it to validated MIR without executing anything.
fn runner_lower_args(case: &Case) -> Vec<String> {
    let mut args = vec![
        "check".to_owned(),
        "--lower".to_owned(),
        "--target".to_owned(),
        "interpreter".to_owned(),
    ];
    append_device_mode_args(&mut args, case);
    args.push(case.input.display().to_string());
    args
}

fn is_check_only_library_candidate(case: &Case) -> bool {
    !case.target.rejects && case.expect.as_ref().is_some_and(|item| item.check_only)
}

/// Detect a failed runner invocation containing the no-entry diagnostic when `check_only` permits
/// a lower-only verdict. The runner is the compiler-backed probe: unlike external target output,
/// its refusal is produced after MIR compilation and is independent of the target's error text.
/// `rejects` pins are excluded because their refusal itself must be judged, not replaced with a
/// successful lowering check.
fn is_library_shaped(case: &Case, output: &Output) -> bool {
    is_check_only_library_candidate(case)
        && !output.status.success()
        && String::from_utf8_lossy(&output.stderr).contains(radix_mir::names::NO_ENTRY_FUNCTION)
}

/// The library-shaped standard: a case that checks must also lower. `check --lower`
/// exits zero only when analysis passed and the MIR validator accepted the lowering. This judge
/// deliberately inspects only status; it does not compare the original run's output or its oracle.
pub(crate) fn judge_lower_pass(lowered: &Output) -> (&'static str, Option<String>) {
    if lowered.status.success() {
        ("pass", None)
    } else {
        (
            "fail",
            Some("library-shaped case checks but does not lower to valid MIR".to_owned()),
        )
    }
}

/// Compare every file oracle against a completed run. The returned reason names the
/// case-relative output path and expected/observed digest (or `<missing>`).
pub(crate) fn compare_file_oracles(oracles: &[FileOracle], output_dir: &Path) -> Option<String> {
    for oracle in oracles {
        let path = output_dir.join(&oracle.path);
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Some(format!(
                    "file SHA-256 mismatch for {}: expected {}, got <missing>",
                    oracle.path.display(),
                    oracle.sha256
                ));
            }
            Err(error) => {
                return Some(format!(
                    "cannot read file oracle {}: expected SHA-256 {}, got error: {error}",
                    oracle.path.display(),
                    oracle.sha256
                ));
            }
        };
        let actual = handroll::sha256_hex(bytes);
        if actual != oracle.sha256 {
            return Some(format!(
                "file SHA-256 mismatch for {}: expected {}, got {}",
                oracle.path.display(),
                oracle.sha256,
                actual
            ));
        }
    }
    None
}

/// Compare a run's captured output against `expected`'s golden and fragment
/// fields, in a fixed order (stdout golden, stderr golden, stdout fragment,
/// stderr fragment). Returns the first mismatch as a short reason, `None`
/// when all supplied comparisons match. Callers pass the goldens read from `expected`'s sections: a
/// missing golden skips that comparison. Goldens follow the section whitespace rule of their
/// format on both streams. Fragments search lossy UTF-8 without newline normalization.
/// `check_only` does not suppress any comparison.
fn judge_output_expectations(
    expected: &Expected,
    expected_stdout: Option<&Golden>,
    expected_stderr: Option<&Golden>,
    output: &Output,
) -> Option<String> {
    if let Some(reason) = expected_stdout.and_then(|golden| golden.stdout_mismatch(&output.stdout))
    {
        return Some(reason);
    }
    // Trap-stderr ruling (operator 2026-11-04): a nonzero expected exit is judged
    // by the exit status, plus a code or class fragment pinned through
    // `stderr_contains`. The trap's stderr wording is the runner's own text and
    // legitimately differs across targets, so a `text stderr` section on a trap
    // case documents the reference wording instead of judging it. A clean-exit
    // case keeps the exact comparison: stderr is then the program's own output
    // (`warn`, `debug`), which every target must reproduce byte for byte.
    if expected.expects_clean_exit() {
        let stderr = without_engine_route_lines(&output.stderr);
        if let Some(reason) = expected_stderr.and_then(|golden| golden.stderr_mismatch(&stderr)) {
            return Some(reason);
        }
    }
    if expected
        .stdout_contains
        .as_ref()
        .is_some_and(|fragment| !String::from_utf8_lossy(&output.stdout).contains(fragment))
    {
        Some("stdout diagnostic mismatch".to_owned())
    } else if expected.stderr_contains.iter().any(|fragment| {
        !diagnostics_contain_token(&String::from_utf8_lossy(&output.stderr), fragment)
    }) {
        Some("stderr diagnostic mismatch".to_owned())
    } else {
        None
    }
}

pub(crate) fn without_engine_route_lines(stderr: &[u8]) -> Vec<u8> {
    let mut filtered = Vec::with_capacity(stderr.len());
    for line in stderr.split_inclusive(|byte| *byte == b'\n') {
        if !line.starts_with(b"engine: ")
            && !line.starts_with(b"device: ")
            && !line.starts_with(b"kernels: ")
        {
            filtered.extend_from_slice(line);
        }
    }
    filtered
}

/// Judge a run-phase pass: the exit status first, then the output
/// expectations. A case that should have an oracle but has none fails here
/// (`expected()` never panics), which keeps a malformed pin from passing by
/// accident.
fn judge_pass(
    case: &Case,
    expected_stdout: Option<&Golden>,
    expected_stderr: Option<&Golden>,
    output: &Output,
) -> (&'static str, Option<String>) {
    if sanitizer_report(&String::from_utf8_lossy(&output.stderr)) {
        return ("fail", Some("sanitizer report on stderr".to_owned()));
    }
    let expected = match case.expected() {
        Ok(expected) => expected,
        Err(reason) => return ("fail", Some(reason)),
    };
    if !exit_matches(expected, &output.status) {
        (
            "fail",
            Some(format!(
                "exit mismatch: {}",
                render_exit_mismatch(expected, &output.status)
            )),
        )
    } else if let Some(reason) =
        judge_output_expectations(expected, expected_stdout, expected_stderr, output)
    {
        ("fail", Some(reason))
    } else {
        ("pass", None)
    }
}

/// Judge a case whose header declares a `diagnostics` reject oracle (its tokens ride the
/// expectation as `reject_tokens`): the child must be refused with every token present — the
/// same oracle `scripta/grammar-reject-harness` enforces on corpus exempla. When
/// `[case.expect].stderr_contains` is supplied, the rendered explanation must also contain that
/// fragment. A clean exit, missing token, or changed explanation fails; a matching refusal reports
/// through the `rejects` label (`rejected`). `None` when the case carries no such oracle, leaving
/// the caller's own judge in charge. Tokens are searched in stderr and stdout concatenated, the
/// same combined view the grammar harness checks, because lanes differ in where diagnostics land.
fn judge_reject_tokens(case: &Case, output: &Output) -> Option<Verdict> {
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    judge_reject_diagnostics(
        case,
        output.status.success(),
        &combined,
        &String::from_utf8_lossy(&output.stderr),
    )
}

fn contains_word_bounded(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let mut offset = 0;
    while let Some(pos) = haystack[offset..].find(needle) {
        let start = offset + pos;
        let end = start + needle.len();
        let left_ok = start == 0 || {
            let b = bytes[start - 1];
            !(b.is_ascii_alphanumeric() || b == b'_')
        };
        let right_ok = end == bytes.len() || {
            let b = bytes[end];
            !(b.is_ascii_alphanumeric() || b == b'_')
        };
        if left_ok && right_ok {
            return true;
        }
        offset = start + 1;
    }
    false
}

fn token_diagnostic_id(token: &str) -> Option<radix::module::diagnostics::DiagnosticId> {
    radix::module::diagnostics::DiagnosticId::from_code(token)
}

pub(crate) fn diagnostic_tokens_match(expected: &str, observed: &str) -> bool {
    expected == observed
        || token_diagnostic_id(expected)
            .zip(token_diagnostic_id(observed))
            .is_some_and(|(a, b)| a == b)
}

pub(crate) fn diagnostics_contain_token(diagnostics: &str, token: &str) -> bool {
    if !radix::module::diagnostics::is_flat_diagnostic_code(token) {
        return diagnostics.contains(token);
    }
    contains_word_bounded(diagnostics, token)
}

pub(crate) fn judge_reject_diagnostic_tokens(
    tokens: &[String],
    succeeded: bool,
    diagnostics: &str,
) -> Option<Verdict> {
    if tokens.is_empty() {
        return None;
    }
    if succeeded {
        return Some((
            "fail",
            Some("diagnostics oracle expected a rejection, but compilation succeeded".to_owned()),
            None,
        ));
    }
    let missing: Vec<&str> = tokens
        .iter()
        .map(String::as_str)
        .filter(|token| !diagnostics_contain_token(diagnostics, token))
        .collect();
    if !missing.is_empty() {
        return Some((
            "fail",
            Some(format!(
                "reject diagnostic token(s) missing: {}",
                missing.join(", ")
            )),
            None,
        ));
    }
    Some((
        "refused",
        Some(tokens.join(", ")),
        Some(RefusalClass::Designed),
    ))
}

/// Judge a reject oracle against diagnostics already summarized by an in-process compiler path.
fn judge_reject_diagnostics(
    case: &Case,
    succeeded: bool,
    diagnostics: &str,
    stderr: &str,
) -> Option<Verdict> {
    let judged =
        judge_reject_diagnostic_tokens(&case.target.reject_tokens, succeeded, diagnostics)?;
    if judged.0 == "refused"
        && let Some(expected) = case.expect.as_ref()
        && let Some(fragment) = expected
            .stderr_contains
            .iter()
            .find(|fragment| !diagnostics_contain_token(stderr, fragment.as_str()))
    {
        return Some((
            "fail",
            Some(format!("reject stderr fragment missing: {fragment}")),
            None,
        ));
    }
    Some(judged)
}

/// Why a `refused` row was refused, for the corpus summary.
#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) enum RefusalClass {
    /// The case's own reject oracle expected this diagnostic.
    Designed,
    /// A capability the compiler has not implemented yet.
    NotYet,
    /// A capability that is never supported on this target.
    Never,
}

impl RefusalClass {
    fn from_issue(issue: &str) -> Self {
        if issue.ends_with("_not_yet") || issue == "rust_mutable_payload_binding_not_built" {
            Self::NotYet
        } else {
            Self::Never
        }
    }

    pub(crate) fn from_diagnostic_id(id: radix::module::diagnostics::DiagnosticId) -> Option<Self> {
        use radix::module::diagnostics::DiagnosticId;
        let name = id.name();
        if name.ends_with("NotYet")
            || matches!(
                id,
                DiagnosticId::RustMutablePayloadBindingNotBuilt
                    | DiagnosticId::EmitterMissingFeatures
            )
        {
            return Some(Self::NotYet);
        }
        if matches!(
            id,
            DiagnosticId::CliCodegenRustOnly
                | DiagnosticId::EngineRefused
                | DiagnosticId::EngineRefused002
                | DiagnosticId::DeviceUnsupported
                | DiagnosticId::PackageTargetUnsupported
                | DiagnosticId::ImportTargetBound
                | DiagnosticId::NondumFunctionForTarget
                | DiagnosticId::LaneRequiresMirBackedTarget
                | DiagnosticId::TargetNotInThisBuild
                | DiagnosticId::GoBareConversionInFailableContext
                | DiagnosticId::GoSizeValueUnbound
                | DiagnosticId::EmittedKernelParallelLoweringUnavailable
                | DiagnosticId::CodegenTargetUnavailable
        ) || name.ends_with("TargetUnsupported")
            || name.ends_with("UnsupportedOnTarget")
            || name.ends_with("GenusCollectionKeyUnsupported")
            || (name.starts_with("Swift")
                && (name.ends_with("Unsupported") || name.ends_with("NotImplemented")))
        {
            return Some(Self::Never);
        }
        None
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Designed => "designed",
            Self::NotYet => "not-yet",
            Self::Never => "never",
        }
    }

    fn parse(label: &str) -> Option<Self> {
        Some(match label {
            "designed" => Self::Designed,
            "not-yet" => Self::NotYet,
            "never" => Self::Never,
            _ => return None,
        })
    }
}

/// A judge's verdict: the row status and reason, plus the refusal class when the status is
/// `refused`. The class rides out of the judge so summaries never have to re-parse the reason
/// prose to recover it.
pub(crate) type Verdict = (&'static str, Option<String>, Option<RefusalClass>);

/// Counts refused rows by class and stamps each refused row with its `refusal` label
/// (and `refusal_feature` for non-designed capability refusals).
#[derive(Default)]
pub(crate) struct RefusalTally {
    designed: usize,
    not_yet: usize,
    never: usize,
    by_feature: BTreeMap<String, usize>,
}

impl RefusalTally {
    /// Stamp a refused row with its class and count it; leave any other row untouched.
    pub(crate) fn record(&mut self, row: &mut Value) {
        if row["status"].as_str() != Some("refused") {
            return;
        }
        let class = row["refusal"]
            .as_str()
            .and_then(RefusalClass::parse)
            .unwrap_or(RefusalClass::Never);
        row["refusal"] = json!(class.label());
        match class {
            RefusalClass::Designed => self.designed += 1,
            RefusalClass::NotYet => self.not_yet += 1,
            RefusalClass::Never => self.never += 1,
        }
        if class != RefusalClass::Designed
            && let Some(feature) = row["reason"].as_str().and_then(extract_refusal_feature)
        {
            row["refusal_feature"] = json!(&feature);
            *self.by_feature.entry(feature).or_insert(0) += 1;
        }
    }

    pub(crate) fn total(&self) -> usize {
        self.designed + self.not_yet + self.never
    }

    pub(crate) fn designed(&self) -> usize {
        self.designed
    }

    pub(crate) fn not_yet(&self) -> usize {
        self.not_yet
    }

    pub(crate) fn never(&self) -> usize {
        self.never
    }

    pub(crate) fn by_feature(&self) -> &BTreeMap<String, usize> {
        &self.by_feature
    }

    /// Render per-feature refusal counts sorted descending by count, then ascending by name.
    pub(crate) fn format_by_feature(&self) -> String {
        let mut entries: Vec<(&String, usize)> =
            self.by_feature.iter().map(|(k, &v)| (k, v)).collect();
        entries.sort_by(|(ka, va), (kb, vb)| vb.cmp(va).then_with(|| ka.cmp(kb)));
        entries
            .into_iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// Extract the structured capability refusal name from a refused row's reason string.
fn extract_refusal_feature(reason: &str) -> Option<String> {
    if let Some((name, _)) = named_capability_refusal(reason) {
        return Some(name);
    }
    let trimmed = reason
        .strip_prefix("build failed: ")
        .or_else(|| reason.strip_prefix("emit failed: "))
        .or_else(|| reason.strip_prefix("run failed: "))
        .unwrap_or(reason);
    let (candidate, _) = trimmed.split_once(": ")?;
    (!candidate.is_empty()
        && candidate
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | ':' | ',')))
    .then(|| candidate.to_owned())
}

/// Carry a verdict's refusal class onto the row it produced.
pub(crate) fn stamp_refusal(row: &mut Value, class: Option<RefusalClass>) {
    if row["status"].as_str() == Some("refused") {
        row["refusal"] = json!(class.unwrap_or(RefusalClass::Never).label());
    }
}

/// Recognize declared target/engine capability diagnostics, never a runtime divergence.
/// Generic code-generation failures and source errors are not capability refusals. The package
/// and codegen envelopes (`PKG001`, `CODEGEN001`, `CODEGEN002`) name the same declarations on
/// different compiler paths, so a named issue is a refusal under any of them. A target absent
/// from this build is one of those declarations: the case was not judged, not failed. An issue
/// ending in `_not_yet` under any uppercase-alphanumeric code is a not-yet refusal by convention.
/// The returned class is `NotYet` for that suffix or the explicitly named Rust payload gap,
/// and `Never` for every other named refusal.
pub(crate) fn named_capability_refusal(diagnostics: &str) -> Option<(String, RefusalClass)> {
    diagnostics
        .split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | ':' | '-')))
        .find_map(|raw_token| {
            let token = raw_token.trim_end_matches(':');
            if radix::module::diagnostics::is_flat_diagnostic_code(token) {
                let id = radix::module::diagnostics::DiagnosticId::from_code(token)?;
                return RefusalClass::from_diagnostic_id(id).map(|class| {
                    let name =
                        if id == radix::module::diagnostics::DiagnosticId::EmitterMissingFeatures {
                            emitter_missing_features_name(diagnostics)
                                .unwrap_or_else(|| token.to_owned())
                        } else {
                            token.to_owned()
                        };
                    (name, class)
                });
            }
            let (code, issue) = token.split_once(':')?;
            let uppercase_alphanumeric = !code.is_empty()
                && code
                    .chars()
                    .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit());
            let matched = matches!(
                (code, issue),
                ("ENGINE001" | "ENGINE002", "refused")
                    | ("CODEGEN001", "emitted_kernel_parallel_lowering_unavailable")
                    | (
                        "CODEGEN001",
                        "go_bare_conversio_in_failable_context" | "go_size_value_unbound"
                    )
                    | (
                        "SEM017",
                        "import_target_bound" | "nondum_function_for_target"
                    )
                    | ("PKG001", "E_DEVICE_UNSUPPORTED")
                    | (
                        "PKG001",
                        "target_not_in_this_build" | "rust_mutable_payload_binding_not_built"
                    )
                    | ("CODEGEN001", "target_unavailable")
                    | ("TARGETLANE001", "lane_requires_mir_backed_target")
            ) || (matches!(code, "PKG001" | "CODEGEN001" | "CODEGEN002")
                && (issue.ends_with("_target_unsupported")
                    || issue.ends_with("_unsupported_on_target")
                    || issue.ends_with("_genus_collection_key_unsupported")
                    || (issue.starts_with("swift_")
                        && (issue.ends_with("_unsupported")
                            || issue.ends_with("_not_implemented")))
                    || issue == "leaf_unsupported_on_target"
                    || issue == "cli_codegen_rust_only"
                    || issue == "clif-subset"
                    || issue == "clif-policy"))
                || (uppercase_alphanumeric && issue.ends_with("_not_yet"));
            matched.then(|| (token.to_owned(), RefusalClass::from_issue(issue)))
        })
        .or_else(|| plugin_capability_refusal(diagnostics))
        .or_else(|| lir_lowering_refusal(diagnostics))
}

/// Extract the missing feature tag list from a rendered `error[E1979] ... missing=<tags>:` line.
fn emitter_missing_features_name(diagnostics: &str) -> Option<String> {
    for line in diagnostics.lines() {
        let trimmed = line.trim_start();
        if !trimmed.contains("error[E1979]") {
            continue;
        }
        if let Some((_, rest)) = trimmed.split_once("missing=") {
            let features = rest.split([':', ' ', '\t']).next().unwrap_or("");
            if !features.is_empty()
                && features
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | ','))
            {
                return Some(format!("missing:{features}"));
            }
        }
    }
    None
}

/// Recognize a structured `radix-lir-lower` refusal on an `error:` line:
/// `error: unsupported MIR feature `<feature>` in <context>`.
///
/// Validation errors and internal unknown-ID errors remain real failures.
fn lir_lowering_refusal(diagnostics: &str) -> Option<(String, RefusalClass)> {
    const MARKER: &str = "unsupported MIR feature `";
    for line in diagnostics.lines() {
        let Some(after_error) = line.trim_start().strip_prefix("error:") else {
            continue;
        };
        let Some((_, rest)) = after_error.split_once(MARKER) else {
            continue;
        };
        let Some((feature, _)) = rest.split_once('`') else {
            continue;
        };
        if !feature.is_empty()
            && feature
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
        {
            return Some((format!("lir:{feature}"), RefusalClass::NotYet));
        }
    }
    None
}

/// Recognize a rendered protocol-1 external emitter plugin capability refusal:
/// `error: [<location>]: [<category>] <message>[ [<shape>]][ (<span_text>)]`.
///
/// Only capability refusal categories (`not_yet`, `never`, `unsupported`,
/// `target_refusal`) qualify. Build, codec, runtime, and internal plugin errors
/// (`[build]`, `[hir_codec]`, etc.) stay failures.
fn plugin_capability_refusal(diagnostics: &str) -> Option<(String, RefusalClass)> {
    for line in diagnostics.lines() {
        let Some(after_error) = line.trim_start().strip_prefix("error:") else {
            continue;
        };
        let Some(after_colon) = after_error.find(": [").map(|idx| &after_error[idx + 3..]) else {
            continue;
        };
        let Some((category, rest)) = after_colon.split_once("] ") else {
            continue;
        };
        if !matches!(
            category,
            "not_yet" | "never" | "unsupported" | "target_refusal"
        ) {
            continue;
        }
        let shape = extract_plugin_refusal_shape(rest);
        let class = match category {
            "not_yet" => RefusalClass::NotYet,
            "never" => RefusalClass::Never,
            "unsupported" => {
                if shape.is_some_and(|s| s.ends_with("_not_yet")) {
                    RefusalClass::NotYet
                } else {
                    RefusalClass::Never
                }
            }
            "target_refusal" => {
                if shape.is_some_and(|s| s.ends_with("_not_yet") || s.ends_with("_deferred")) {
                    RefusalClass::NotYet
                } else {
                    RefusalClass::Never
                }
            }
            _ => continue,
        };
        let name = shape.unwrap_or(category).to_owned();
        return Some((name, class));
    }
    None
}

/// Extract the trailing `[<shape>]` identifier from a rendered plugin refusal
/// message, ignoring an optional trailing `(<span_text>)` suffix.
fn extract_plugin_refusal_shape(message: &str) -> Option<&str> {
    let trimmed = message.trim_end();
    let without_span = if let Some(prefix) = trimmed.strip_suffix(')') {
        prefix
            .rsplit_once(" (")
            .map_or(trimmed, |(before, _)| before.trim_end())
    } else {
        trimmed
    };
    let inner = without_span.strip_suffix(']')?;
    let (_, candidate) = inner.rsplit_once(" [")?;
    (!candidate.is_empty()
        && candidate
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-')))
    .then_some(candidate)
}

fn judge_compile_failure(case: &Case, diagnostics: &str) -> Verdict {
    if let Some(judged) = judge_reject_diagnostics(case, false, diagnostics, diagnostics) {
        return judged;
    }
    if let Some(judged) = judge_compile_reject_expectation(case, diagnostics) {
        return judged;
    }
    if let Some((name, class)) = named_capability_refusal(diagnostics) {
        (
            "refused",
            Some(format!("{name}: {diagnostics}")),
            Some(class),
        )
    } else {
        ("fail", Some(diagnostics.to_owned()), None)
    }
}

/// A case's own oracle can describe a compile-phase rejection: an expected nonzero exit plus the
/// stderr fragment its refusal must carry. A compiler failure is already nonzero, so a matching
/// fragment meets that case, which passes instead of counting as an unexplained failure. This
/// does not manufacture an oracle: a case without both expectations still fails.
fn judge_compile_reject_expectation(case: &Case, diagnostics: &str) -> Option<Verdict> {
    let expected = case.expected().ok()?;
    if !expected.exit_nonzero {
        return None;
    }
    if expected.stderr_contains.is_empty() {
        return None;
    }
    expected
        .stderr_contains
        .iter()
        .all(|fragment| diagnostics_contain_token(diagnostics, fragment.as_str()))
        .then(|| {
            (
                "pass",
                Some(format!(
                    "compile-time rejection matched the case oracle: {}",
                    expected.stderr_contains.join(", ")
                )),
                None,
            )
        })
}

/// Judge a case-owned diagnostic oracle, otherwise compare the ordinary output oracle.
fn judge_case_output(case: &Case, expected_stdout: Option<&Golden>, output: &Output) -> Verdict {
    if let Some(judged) = judge_reject_tokens(case, output) {
        return judged;
    }
    let stderr = case
        .expect
        .as_ref()
        .and_then(|item| item.stderr.as_ref())
        .map(Fixture::read);
    let (status, reason) = judge_pass(case, expected_stdout, stderr.as_ref(), output);
    (status, reason, None)
}

pub(crate) fn judge_run_timeout(
    _case: &Case,
    timeout_reason: String,
) -> (&'static str, Option<String>) {
    ("fail", Some(timeout_reason))
}

/// Recognize common sanitizer markers as disqualifying output for a known run failure.
/// This is a substring filter over stderr, not a parser or an exhaustive detector; it prevents a
/// memory/undefined-behavior report from accidentally satisfying an unrelated failure pin.
pub(crate) fn sanitizer_report(stderr: &str) -> bool {
    [
        "runtime error:",
        "AddressSanitizer:",
        "ERROR: LeakSanitizer",
        "WARNING: ThreadSanitizer",
        "WARNING: MemorySanitizer",
        "UndefinedBehaviorSanitizer:",
    ]
    .iter()
    .any(|marker| stderr.contains(marker))
}

/// Render the expected rule and observed process termination for an exit mismatch.
/// Nonzero expectations accept every unsuccessful termination, including signals; exact-code
/// expectations match only the corresponding process exit code.
fn render_exit_mismatch(expected: &Expected, status: &std::process::ExitStatus) -> String {
    let expected = if expected.exit_nonzero {
        "nonzero".to_owned()
    } else {
        format!("exit code {}", expected.exit)
    };
    let observed = if let Some(code) = status.code() {
        format!("exit code {code}")
    } else {
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            status.signal().map_or_else(
                || "unknown exit status".to_owned(),
                |signal| format!("signal {signal}"),
            )
        }
        #[cfg(not(unix))]
        {
            "unknown exit status".to_owned()
        }
    };
    format!("expected {expected}, got {observed}")
}

/// Match an exact process exit code unless the oracle accepts any unsuccessful status.
/// The latter includes signal termination; an exact code never matches a status with no code.
fn exit_matches(expected: &Expected, status: &std::process::ExitStatus) -> bool {
    if expected.exit_nonzero {
        !status.success()
    } else {
        status.code() == Some(expected.exit)
    }
}

/// A case row for trouble that is a fact about the harness or the
/// environment (a stdin fixture that cannot be opened, a child that cannot start or
/// overran its bound), not a verdict about the program. Such a row must fail
/// the run: ignoring it would let a broken fixture pass as green.
fn case_error(case: &Case, reason: &str, started: Instant) -> Value {
    json!({
        "schema": 1, "type": "case", "case": case.id, "target": "interpreter",
        "status": "fail", "reason": reason,
        "timing_ms": {"total": ms(started)}
    })
}

/// Elapsed milliseconds since `started`, rounded to whole microseconds so
/// the JSON rows stay compact while keeping sub-millisecond phases visible.
fn ms(started: Instant) -> f64 {
    (started.elapsed().as_secs_f64() * 1_000_000.0).round() / 1_000.0
}

/// A corpus suite that could not be loaded, and the exit status that names
/// why: a bad `corpus.toml` or case file is `exit_status::CONFIG` (the
/// default for a message), an unreadable one `exit_status::NO_INPUT`, a
/// target the suite has no recipe for `exit_status::USAGE`.
struct SuiteError {
    /// Classified process status, preserved until the command chooses to exit.
    status: i32,
    /// Human-readable detail carried unchanged into the JSON error row.
    message: String,
}

impl SuiteError {
    /// A load failure with its typed exit status (see the struct docs for
    /// which status names which cause).
    fn with_status(status: i32, message: String) -> Self {
        Self { status, message }
    }

    /// Report the failure as the stream's one `type: "error"` row and exit
    /// with the carried status: no case rows are printed, because no case ran.
    fn exit(&self) -> ! {
        fail_with(self.status, &self.message)
    }
}

impl std::fmt::Display for SuiteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl From<String> for SuiteError {
    /// A bare message is a configuration error: the manifest itself (or the
    /// suite that should carry it) is wrong, which is what `CONFIG` names.
    fn from(message: String) -> Self {
        Self::with_status(exit_status::CONFIG, message)
    }
}

/// Print the corpus error row on stdout (the JSON-lines stream stays
/// parseable) and exit with `status`.
fn fail_with(status: i32, message: &str) -> ! {
    println!(
        "{}",
        json!({"schema": 1, "type": "error", "message": message})
    );
    std::process::exit(status);
}

/// A failure with no known class.
fn fail(message: &str) -> ! {
    fail_with(exit_status::FAILURE, message)
}

/// A bad corpus invocation: an option or target the suite cannot serve.
fn fail_usage(message: &str) -> ! {
    fail_with(exit_status::USAGE, message)
}

/// A bad suite, case or target recipe configuration.
fn fail_config(message: &str) -> ! {
    fail_with(exit_status::CONFIG, message)
}

/// A feature, executor or tool this binary or host does not have.
fn fail_unavailable(message: &str) -> ! {
    fail_with(exit_status::UNAVAILABLE, message)
}

/// A corpus workspace or staged artifact that cannot be written.
fn fail_cant_create(message: &str) -> ! {
    fail_with(exit_status::CANT_CREATE, message)
}

/// An internal inconsistency in the corpus run itself.
#[cfg(any(test, feature = "corpus-rust"))]
fn fail_software(message: &str) -> ! {
    fail_with(exit_status::SOFTWARE, message)
}

/// Register `faber-corpus` command and worker callbacks with `faber-cli-core`.
pub fn install_corpus_hooks() {
    faber_cli_core::corpus_hook::install(faber_cli_core::corpus_hook::CorpusHooks {
        cmd_corpus,
        metal_worker_run: metal_worker::run,
        unified_worker_run: unified_worker::run,
        compile_worker_run_from_args: mesh::compile_worker::run_from_args,
    });
}
