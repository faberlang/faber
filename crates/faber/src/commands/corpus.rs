//! Suite loading, target dispatch, bounded children, and runner verdicts for `faber corpus`.
//!
//! Accepts CLI `CorpusArgs`: either a directory containing `corpus.toml` or a bare source/package
//! input. Loading constructs `Case` records with one selected `TargetExpectation`, merged output
//! oracles, working directories, and timeouts. All suite cases are validated before selection or
//! execution, so filtering cannot hide a malformed unselected case. There are no compiler arenas
//! here: child commands and target executors own analysis, analyzed HIR, and validated MIR.
//!
//! A case's stdin and its stdout and stderr oracles live only in its input file, as
//! `+++ text|json|jsonl|base64 stdin|stdout|stderr` sections (a package input uses its entry
//! unit's file). A stream with no section is not fed or not compared: a case with no sections
//! passes when it compiles and exits cleanly. A present-but-empty `text` section is an oracle
//! too (operator decision 2026-11-04): it expects the stream to be exactly empty at run — empty
//! after the section whitespace rule, so whitespace-only output passes and any visible character
//! fails — while a missing section stays unchecked. There are no `.expected` sidecars and no
//! `--expected` flag; `[expect].files` pins SHA-256 digests for named output files. A runner case
//! passes such a path through an argument of the form `{file:relative/path}`; every lane that runs
//! the program (`runner`, `clif-jit`, the external recipes, `rust` and `canonical`) resolves it
//! inside a fresh per-run directory and hashes the output after execution. Lanes that never run
//! the program (`roundtrip`, `mir`, `gpu`) leave file oracles unjudged, as they do stream
//! sections. The other `[expect]` keys include `stdout_contains`,
//! `stderr_contains`, `exit`, `exit_nonzero` and `check_only`.
//!
//! A suite holds two kinds of case. A directory with a `case.toml` is a case (`input`, pins and
//! oracle options in the manifest). Any other `.fab` file under the cases directory is a
//! single-file case: it is its own input, its id is its path relative to the cases directory, and
//! its optional `[case]` table in the file header (`+++ toml`, or the legacy pair) carries the
//! options `case.toml` would: `group`, `category`, `domain`, `args`, `[case.expect]`,
//! `[case.targets.<name>]` and `[case.default]` (a pin for any target it does not name). A
//! single-file header may also carry the corpus reject oracle `diagnostics = ["CODE:issue", ...]`
//! (operator decision 2026-11-04): the case is then refused with every token present on any
//! target it runs on — the same key `scripta/grammar-reject-harness` enforces on exempla — and
//! an explicit pin still overrides it. `[case.expect].stderr_contains` can additionally pin the
//! rendered explanation. A `runner` or `clif-jit` target pin may set `device_mode = "explicit"`
//! or `"eligible"`; both in-memory lanes forward that choice to `--device-mode` (the `clif-jit`
//! lane reading the runner pin when it has none of its own) and leave the CLI default untouched
//! when omitted. Other header keys belong to the corpus and the compiler and are
//! ignored. A bare input is judged the same way as a single-file case.
//!
//! Target dispatch is separate from compiler target availability. `runner` executes here;
//! feature-gated `rust`, `canonical`, `gpu`, and `clif-jit` executors live in sibling files under
//! `corpus/`. Other names use `external.rs` and a recipe: the suite's `[targets.<name>]` table
//! when it declares one, else the harness default for a standard target (`standard_targets.rs`)
//! — targets are invocation-scoped, so a suite need not pin the target list it runs on.
//! `selection.rs` owns selectors and
//! domain/category validation; product compilation/execution lives in `faber_cli::package`.
//!
//! Loader invariants: manifest versions and known keys are checked, every selected target has a
//! case or inherited expectation (a single-file case defaults to an ordinary `pass`), and failure
//! pins identify a supported phase and oracle. A run-phase `timeout` known-fail pin requires a
//! positive target `timeout_secs` and carries no diagnostic or output oracle.
//! `rejects` shares known-failure judging but retains its report label; not-applicable pins carry
//! a reason and run no program. Case-relative paths reject absolute or parent components, and
//! named-root inputs additionally undergo canonical containment checks. Ordinary input paths have
//! lexical checks, not a symlink sandbox. Sections are read at load time.
//!
//! Effects include reading manifests and input files, locating or materializing runtimes, launching child
//! commands, draining both output pipes, and killing process groups on timeout. Build executors may
//! write under the suite workspace (`suite_workspace`: `<repo>/target/corpus/<suite path>/<lane>`,
//! never inside the suite). The runner caps concurrency and restores suite order before printing
//! schema-1 JSON case rows and a final summary to stdout; its human summary goes to stderr. Other
//! executors own their corresponding row and summary production.
//!
//! Load/configuration failures stop before execution with classified exit statuses; `fail_*`
//! helpers print a JSON error row. Missing features use the relevant feature gate. During runner
//! execution, unreadable stdin fixtures and child errors become failing rows rather than aborting
//! later cases; a timeout matches only a run-phase `failure_kind = "timeout"` pin. Worker panics are
//! resumed on the main thread, not converted to verdicts.
//! A completed runner summary returns normally only when at least one case was judged and none
//! failed; all-not-applicable or failing runner runs exit 1. The roundtrip executor treats a
//! non-empty suite with a group-level target expectation of `not-applicable` as a successful
//! no-op when every selected case is not applicable; an empty selection or all-N/A per-case pins
//! still fail. Executor-wide setup failures may exit earlier.

pub(super) mod shared;

#[cfg(feature = "hir-rust")]
mod canonical;
#[cfg(feature = "mir-clif")]
mod clif_jit;
mod external;
#[cfg(test)]
#[path = "corpus/file_oracle_test.rs"]
mod file_oracle_test;
mod fixture;
#[cfg(feature = "mir-llvm")]
mod gpu;
#[cfg(test)]
#[path = "corpus_runner_test.rs"]
mod runner_test;
#[cfg(feature = "hir-rust")]
mod rust;
mod selection;
#[cfg(test)]
#[path = "corpus/selection_test.rs"]
mod selection_test;
mod sibling;
mod standard_targets;
#[cfg(test)]
#[path = "corpus/standard_targets_test.rs"]
mod standard_targets_test;
mod test_section;

use crate::cli::CorpusArgs;
use faber_cli::exit_status;
use faber_cli::package;
use fixture::{Fixture, Golden, InputSections, read_input_sections, stdin_stream};
#[cfg(any(not(feature = "hir-rust"), not(feature = "mir-llvm")))]
use radix::module::codegen::Target;
use serde::Deserialize;
use serde_json::{Value, json};
#[cfg(test)]
use shared::{ChildError, DrainMessage, collect_drains};
use shared::{directory_entries, json_line, parse_toml, run_bounded};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

/// File name that marks a directory as a case.
const CASE_MANIFEST: &str = "case.toml";
/// A directory holding one (and no `case.toml`) is a package case.
const PACKAGE_MANIFEST: &str = "faber.toml";

/// Default wall-clock bound, in seconds, for a case child; individual run pins may override it.
/// Setup uses at least this bound, while process cleanup can add drain grace.
const CASE_TIMEOUT_SECS: u64 = 120;
/// Bound for one suite-level step shared by every case: a batched Cargo build or a
/// target prepare command. Those compile many members at once and legitimately outlast
/// a single case.
const SUITE_STEP_TIMEOUT: Duration = Duration::from_secs(600);
/// Iterate diagnostics with refusals before advisory warnings, preserving source order per group.
///
/// Analysis can report warnings before a later target error; corpus reasons lead with the blocker
/// while retaining the original order within each severity group.
pub(super) fn diagnostics_error_first<'a>(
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
    /// Shared known-results file, relative to the suite root (see `KnownResults`).
    known_results: Option<PathBuf>,
    /// Expectation group of the suite's self-describing cases whose header names none, so the
    /// suite's `[expectations.<group>]` rows apply to them.
    group: Option<String>,
    /// True when the `rust` and `canonical` lanes must run against the runtime
    /// embedded in this binary rather than a path the suite configures; the
    /// suite then must not set those targets' `runtime` at all.
    #[serde(default)]
    embedded_only: bool,
    /// The `[targets.<name>]` recipe table. Only the selected target's recipe
    /// is loaded; the built-in executors (`runner`, `clif-jit`) need none, and
    /// a standard target the table does not name falls back to the harness
    /// default recipe (`standard_targets.rs`), so this table is overrides only.
    #[serde(default)]
    targets: BTreeMap<String, SuiteTarget>,
    /// Named input directories (`[roots]`), which may be outside the suite. A case selects one
    /// with `input_root`; its canonicalized input must remain inside that canonical root.
    #[serde(default)]
    roots: BTreeMap<String, PathBuf>,
    /// Group-level pins (`[expectations.<group>.<target>]`) a case
    /// inherits when neither it nor the `clif-jit` fallback supplies a pin.
    #[serde(default)]
    expectations: BTreeMap<String, BTreeMap<String, TargetExpectation>>,
    /// Domain name to its categories; the partition `--domain`/`--category` select by.
    #[serde(default)]
    domains: BTreeMap<String, Vec<String>>,
    /// Category of each product package, which has no corpus frontmatter. The
    /// generator reads it; the loader only checks the categories are in the table.
    #[serde(default)]
    product_categories: BTreeMap<String, String>,
}

/// One `[targets.<name>]` recipe: how the `external` lane turns a case's
/// emitted source into a runnable artifact. The built-in executors (`runner`,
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
    /// `build`, `emit`, `roundtrip`, `mir` or `none`. The `gpu` lane instead
    /// requires `mode = "gpu"`. The lane validates the rest of the recipe
    /// against the mode (for example `external` needs `extension` and `run`).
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
}

/// A suite after loading, for one selected target: the validated cases in
/// suite order, that target's recipe (absent for the built-in executors), and
/// the domain table the selectors partition by, when the suite has one.
struct LoadedSuite {
    /// Case records sorted by manifest path; selection retains their relative order.
    cases: Vec<Case>,
    /// True only when the suite's group-level expectation explicitly marks this target N/A.
    /// Roundtrip uses this to distinguish a declared suite-level no-op from an accidental
    /// selection containing only per-case N/A pins.
    group_target_not_applicable: bool,
    /// Selected recipe with resolved runtime context; `None` for `runner` and `clif-jit`.
    recipe: Option<SuiteTarget>,
    /// Validated category partition, or `None` when the suite declares no domains.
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
    /// Expectation group this case inherits pins from when it has none of its
    /// own for a target.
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
    /// Base `[expect]` oracle merged under the target pin's own `expect`.
    expect: Option<RawExpected>,
    /// Per-target pins; the selected target's is taken (with the `clif-jit`
    /// fallback to `runner`).
    #[serde(default)]
    targets: BTreeMap<String, TargetExpectation>,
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
    /// Base `[case.expect]` oracle merged under the target pin's own `expect`.
    expect: Option<RawExpected>,
    /// Per-target pins, `[case.targets.<name>]`.
    #[serde(default)]
    targets: BTreeMap<String, TargetExpectation>,
    /// Pin for any target the case does not name, `[case.default]`.
    default: Option<TargetExpectation>,
}

/// A case read from its manifest or file header but not yet resolved for a target: where it is,
/// what it asked for, and the sections of its input.
struct CaseSpec {
    /// Case id for rows and diagnostics.
    id: String,
    /// Absolute input path: a `.fab` source or a package directory.
    input: PathBuf,
    /// Working directory for the case's children.
    dir: PathBuf,
    /// True when the input was selected through a suite `input_root`: the case then always has an
    /// oracle (default exit 0), and its working directory is the input's own.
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
    /// See `CaseHeader::default`; always `None` for a `case.toml` case.
    default: Option<TargetExpectation>,
    /// Reject-oracle tokens from a single-file header's top-level `diagnostics`
    /// key, in the written order; empty when the header carries no key.
    diagnostics: Vec<String>,
    /// The input header's top-level `category` (reference frontmatter); it becomes the case's
    /// category only in a suite that declares `[domains]` (`CaseOverlay`).
    frontmatter_category: Option<String>,
    /// The streams the input file declares.
    sections: InputSections,
}

/// An `[expect]` table as written in a manifest or header. Field meanings are documented on
/// `Expected`; the two layers exist so a target pin can overlay a case-wide base with per-target
/// values. The stdout and stderr oracles are sections of the input file, never keys here.
#[derive(Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawExpected {
    /// Exact exit code required (see `Expected::exit`).
    exit: Option<i32>,
    /// Set when any nonzero exit satisfies the oracle.
    exit_nonzero: Option<bool>,
    /// Fragment that must appear somewhere in stdout.
    stdout_contains: Option<String>,
    /// Fragment that must appear somewhere in stderr.
    stderr_contains: Option<String>,
    /// SHA-256 oracles for named output files, relative to the lane's fresh output directory.
    /// Each path must be passed as an argument using `{file:<path>}`.
    files: Option<Vec<FileOracle>>,
    /// Permit an exit-only pass without an output assertion. Normal run judging still compares
    /// any supplied goldens/fragments; see `Expected::check_only` for the library fallback.
    check_only: Option<bool>,
}

/// SHA-256 expectation for one output file produced by a case's run.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileOracle {
    /// Output path relative to the fresh per-run directory.
    path: PathBuf,
    /// Expected SHA-256 digest as 64 hexadecimal characters.
    sha256: String,
}

/// The merged output oracle a judge compares one run against: the case-wide
/// `[expect]` overlaid by the target pin's own `expect` (target values win
/// field by field), with `exit = 0` and `exit_nonzero = false` defaulted.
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
    /// Fragment stderr must contain.
    stderr_contains: Option<String>,
    /// Permit an exit-only execution pass when no output oracle is supplied. Normal run judging
    /// still compares other output assertions. On the runner lane this also permits the no-entry
    /// fallback: a passing pin is then judged only by check/lower success, ignoring output oracles.
    check_only: bool,
}

/// One `[targets.<name>]` pin in a case (or the group pin it inherited):
/// what the selected target must do with this case and how a divergence from
/// that is recognized.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct TargetExpectation {
    /// The verdict shape this pin asks for.
    outcome: Outcome,
    /// Where the pinned behavior is observed: `emit`, `build`, `run`, or
    /// `format` on the `canonical` lane. `None` means the executor's default
    /// phase (the run, for the in-memory lanes; lint for canonical). A passing canonical
    /// pin must explicitly select `run` to build an executable and compare runtime output.
    phase: Option<String>,
    /// What oracle a `known-fail` pin has: `diagnostic` (the default), stdout/stderr mismatch,
    /// `nonzero-exit`, `exit-mismatch`, or `timeout`. Output mismatch, exit, and timeout pins
    /// have their matching run oracles.
    /// `exit-mismatch` judge run output/status; `timeout` requires the run phase and a positive
    /// `timeout_secs`. The `runner` and `clif-jit` lanes accept stdout/stderr mismatch and timeout but
    /// reject exit-only failure kinds. Timeout pins use no diagnostic or output oracle.
    failure_kind: Option<String>,
    /// Exact process exit code sustaining a known `exit-mismatch` run pin. `None` leaves the
    /// observed divergence unpinned beyond differing from the expected code. When present,
    /// validation also requires a different expected exit and a stderr fragment.
    observed_exit: Option<i32>,
    /// Program arguments replacing the case-wide list; `Some([])` deliberately clears it.
    args: Option<Vec<String>>,
    /// Compiler device admission for in-memory executions; omitted leaves faber's explicit
    /// default. This setting is only meaningful for the `runner` and `clif-jit` targets.
    device_mode: Option<crate::cli::DeviceMode>,
    /// Diagnostic fragment (or rustfmt/Clippy text) naming a diagnostic failure; required for
    /// diagnostic `known-fail`/`rejects` pins and expected emit rejection on a passing case.
    /// Output/status failure kinds have their own oracles instead.
    diagnostic_contains: Option<String>,
    /// Why a `not-applicable` pin does not apply; required, and surfaced in
    /// the case row.
    reason: Option<String>,
    /// Per-target `expect` overlay; absent fields inherit the case-wide base, while absent
    /// tables leave the base untouched.
    expect: Option<RawExpected>,
    /// Bound for the run phase in seconds; `timeout_secs`, or the default case bound. A known
    /// `timeout` failure pin requires this to be explicitly set and positive. Setup phases use
    /// `setup_timeout` instead.
    timeout_secs: Option<u64>,
    /// Optional human-readable justification for a genuine `known-fail` pin; absence is accepted.
    /// If supplied it must be nonblank, and is refused on other outcomes, including `rejects`.
    known_fail_why: Option<String>,
    /// Set at load when the written outcome was `rejects`: the refusal is the
    /// tested behavior, so the pin shares the known-fail machinery but
    /// reports under its own label (`relabel_expected_fail`).
    #[serde(skip)]
    rejects: bool,
    /// The reject-oracle tokens a single-file case's header `diagnostics` key
    /// declares (operator decision 2026-11-04): the case must be refused with
    /// every `CODE:issue` token present. Empty for every written pin — this is
    /// the synthesized header oracle, not pin schema — so the tokens ride along
    /// the expectation they created and the judges read them off the `Case`.
    #[serde(skip)]
    reject_tokens: Vec<String>,
}

impl TargetExpectation {
    /// The ordinary pin: the target must pass, with no phase, oracle kind, arguments or bound
    /// of its own. A single-file case with no pin of its own gets this one.
    fn pass() -> Self {
        Self {
            outcome: Outcome::Pass,
            phase: None,
            failure_kind: None,
            observed_exit: None,
            args: None,
            device_mode: None,
            diagnostic_contains: None,
            reason: None,
            expect: None,
            timeout_secs: None,
            known_fail_why: None,
            rejects: false,
            reject_tokens: Vec::new(),
        }
    }
}

/// What a case pins for one target.
#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "kebab-case")]
enum Outcome {
    /// Match the lane's passing oracle; an emit-phase pass may intentionally expect refusal
    /// when its nonzero exit and diagnostic are pinned.
    Pass,
    /// The target is known to fail the case today; the pin names the phase and
    /// a stable oracle, and a passing run is itself a failure (a stale pin).
    KnownFail,
    /// The target does not apply to this case; reported without judging, and
    /// a run of only such cases proved nothing (it cannot exit green).
    NotApplicable,
    /// The target must refuse at the pinned phase (including format on the canonical lane).
    /// Kept distinct from `KnownFail` on disk, folded into it at load so the same phase/oracle
    /// checks apply; `TargetExpectation::rejects` preserves its final report label.
    Rejects,
}

/// An `Outcome` that a target actually judges; `NotApplicable` cases are
/// reported before judging and never reach it.
#[derive(Clone, Copy)]
enum Judged {
    /// The pin asks for success; success is the only passing verdict.
    Pass,
    /// The pin expects the pinned failure to reproduce exactly as pinned.
    KnownFail,
}

impl Outcome {
    /// Fold into the judging vocabulary: pass and known-fail (a `rejects` pin
    /// arrives already folded, with `rejects` set) are judged; not-applicable
    /// is only ever reported.
    fn judged(self) -> Option<Judged> {
        match self {
            Self::Pass => Some(Judged::Pass),
            Self::KnownFail | Self::Rejects => Some(Judged::KnownFail),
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
    /// True when this target's N/A pin was inherited from the suite's declared default group.
    inherits_suite_group_not_applicable: bool,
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
}

impl Case {
    /// Restore `rejected` only for a reproduced `rejects` pin; leave every other status unchanged.
    /// The shared known-fail judge does not decide whether refusal is a defect or desired behavior.
    pub(super) fn relabel_expected_fail(&self, status: &'static str) -> &'static str {
        if status == "expected-fail" && self.target.rejects {
            "rejected"
        } else {
            status
        }
    }

    /// The diagnostic fragment a diagnostic known-fail pins. Validation guarantees it;
    /// a miss is reported as a case failure, never a panic.
    fn known_fragment(&self) -> Result<&str, String> {
        self.target
            .diagnostic_contains
            .as_deref()
            .ok_or_else(|| format!("{}: known-fail case has no diagnostic_contains", self.id))
    }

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
}

/// One summary status shared by every target: failures win, otherwise at least one judged result
/// is required. Callers count reproduced `rejects` with `passed`, and not-applicable in neither
/// success count. An empty or all-not-applicable run returns `no-applicable-cases`.
fn summary_status(passed: usize, expected_failures: usize, failed: usize) -> &'static str {
    if failed != 0 {
        "fail"
    } else if passed == 0 && expected_failures == 0 {
        "no-applicable-cases"
    } else {
        "pass"
    }
}

/// Check authorization after selection: every selected N/A pin must come from the suite's
/// declared group, not from a case-local override or another group.
fn selected_cases_inherit_group_noop(group_declares_not_applicable: bool, cases: &[Case]) -> bool {
    group_declares_not_applicable
        && cases
            .iter()
            .all(|case| case.inherits_suite_group_not_applicable)
}

/// A non-empty roundtrip suite may declare at group level that all cases are not applicable (as
/// the product suite does for directory inputs). Treat that declared no-op as success without
/// letting per-case N/A pins, an empty selection, or any failing row pass.
fn roundtrip_summary_status(
    cases: usize,
    passed: usize,
    expected_failures: usize,
    not_applicable: usize,
    failed: usize,
    group_declares_not_applicable: bool,
) -> &'static str {
    if group_declares_not_applicable && cases > 0 && not_applicable == cases && failed == 0 {
        "pass"
    } else {
        summary_status(passed, expected_failures, failed)
    }
}

/// Load and select cases, dispatch the selected executor, or execute the runner lane here.
///
/// `args.input` is made absolute. Bare source/package inputs support only `runner` and `clif-jit`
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
pub(super) fn cmd_corpus(args: &CorpusArgs) {
    let started = Instant::now();
    let input = package::absolutize_path(&args.input);
    let discovering = Instant::now();
    let suite = if input.is_dir() && input.join("corpus.toml").is_file() {
        let mut suite = load_suite(&input, &args.target).unwrap_or_else(|error| error.exit());
        let selectors = selection::Selectors {
            domains: args.domain.clone(),
            categories: args.category.clone(),
            cases: args.case.clone(),
            filter: args.filter.clone(),
        };
        suite.cases = selection::select(suite.cases, suite.domains.as_ref(), &selectors)
            .unwrap_or_else(|error| match error {
                selection::SelectionError::Usage(message)
                | selection::SelectionError::Empty(message) => fail_usage(&message),
            });
        suite.group_target_not_applicable =
            selected_cases_inherit_group_noop(suite.group_target_not_applicable, &suite.cases);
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
        // The built-in executors (`runner`, `clif-jit`) run the input through
        // this faber binary itself; every other target is recipe-driven.
        if !matches!(args.target.as_str(), "runner" | "clif-jit") {
            fail_usage("non-runner targets require a suite with a target recipe");
        }
        LoadedSuite {
            cases: vec![single_case(&input, &args.target).unwrap_or_else(|error| error.exit())],
            group_target_not_applicable: false,
            recipe: None,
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
    // Each executor owns its reporting and failure exits. Return after a successful dispatch
    // so those same cases cannot accidentally run again on the default runner lane.
    if args.target == "rust" {
        #[cfg(not(feature = "hir-rust"))]
        package::target_gate::exit_target_not_in_this_build(Target::HirRust);
        #[cfg(feature = "hir-rust")]
        {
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
                discover_ms,
                started,
            );
            return;
        }
    }
    if args.target == "canonical" {
        #[cfg(not(feature = "hir-rust"))]
        package::target_gate::exit_target_not_in_this_build(Target::HirRust);
        #[cfg(feature = "hir-rust")]
        {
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
                discover_ms,
                started,
            );
            return;
        }
    }
    if args.target == "gpu" {
        #[cfg(not(feature = "mir-llvm"))]
        package::target_gate::exit_target_not_in_this_build(Target::MirLlvm);
        #[cfg(feature = "mir-llvm")]
        {
            gpu::execute(&suite.cases, &input, discover_ms, started);
            return;
        }
    }
    if args.target == "clif-jit" {
        #[cfg(not(feature = "mir-clif"))]
        fail_unavailable("clif-jit corpus target requires a faber build with feature `mir-clif`");
        #[cfg(feature = "mir-clif")]
        {
            clif_jit::execute(&suite.cases, &faber, discover_ms, started);
            return;
        }
    }
    if args.target != "runner" {
        external::execute(
            &suite.cases,
            &input,
            &args.target,
            suite
                .recipe
                .as_ref()
                .unwrap_or_else(|| fail_config("external target requires a suite target recipe")),
            suite.group_target_not_applicable,
            &faber,
            discover_ms,
            started,
        );
        return;
    }

    // The default `runner` target is the one lane executed in this module
    // rather than dispatched to a submodule.
    let mut passed = 0;
    let mut rejected = 0;
    let mut expected_failures = 0;
    let mut not_applicable = 0;
    let mut failed = 0;
    // Independent children benefit from bounded parallelism; cap the fan-out at four to avoid
    // letting one launcher consume every available processor during compilation/lowering.
    // Atomic indices give each case one owner. Results are sorted before printing so scheduling
    // affects timings, not JSON row order.
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(4)
        .min(suite.cases.len().max(1));
    let next = AtomicUsize::new(0);
    let mut rows = Vec::with_capacity(suite.cases.len());
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let next = &next;
            let cases = &suite.cases;
            let faber = &faber;
            handles.push(scope.spawn(move || {
                let mut out = Vec::new();
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(case) = cases.get(index) else {
                        break;
                    };
                    out.push((index, run_case(case, faber)));
                }
                out
            }));
        }
        for handle in handles {
            match handle.join() {
                Ok(found) => rows.extend(found),
                Err(payload) => std::panic::resume_unwind(payload),
            }
        }
    });
    rows.sort_by_key(|(index, _)| *index);
    for (_, result) in rows {
        match result["status"].as_str() {
            Some("pass") => passed += 1,
            Some("rejected") => rejected += 1,
            Some("expected-fail") => expected_failures += 1,
            Some("not-applicable") => not_applicable += 1,
            _ => failed += 1,
        }
        match json_line(&result) {
            Ok(line) => println!("{line}"),
            Err(error) => {
                eprintln!("error: could not serialize corpus result row: {error}");
                exit_status::exit_software();
            }
        }
    }
    let status = summary_status(passed + rejected, expected_failures, failed);
    // Keep a grep-friendly `failed: <n>` total for human logs on stderr without contaminating
    // the machine-readable JSON-lines stream on stdout.
    eprintln!(
        "corpus {} summary: {} case(s): {passed} passed, {rejected} rejected, {expected_failures} expected-fail, {not_applicable} not-applicable, failed: {failed} [{status}]",
        args.target,
        suite.cases.len()
    );
    match json_line(&json!({
        "schema": 1,
        "type": "summary",
        "target": args.target,
        "cases": suite.cases.len(),
        "passed": passed,
        "rejected": rejected,
        "expected_failures": expected_failures,
        "not_applicable": not_applicable,
        "failed": failed,
        "status": status,
        "timing_ms": {"discover": discover_ms, "total": ms(started)}
    })) {
        Ok(line) => println!("{line}"),
        Err(error) => {
            eprintln!("error: could not serialize corpus summary: {error}");
            exit_status::exit_software();
        }
    }
    if status != "pass" {
        std::process::exit(1);
    }
}

/// Build the one-case "suite" for a bare input (no `corpus.toml`). The case is judged like a
/// single-file suite case: its stream sections are its oracle and stdin, a missing section is not
/// checked, and with no `[case]` header it pins an ordinary `pass` with the default runner bound,
/// an empty argv, and exit 0. A package input takes its sections from its entry unit.
///
/// `input` must be absolute (the command absolutizes it first). A package whose entry cannot be
/// discovered returns a classified diagnostic, and so does an input that does not exist; a file
/// with no parent is a configuration error. Only `runner` and `clif-jit` reach here, so the
/// header's `[case.targets]` is read for `target` with the usual `clif-jit` fallback.
fn single_case(input: &Path, target: &str) -> Result<Case, SuiteError> {
    let unit = if input.exists() {
        section_unit(input)?
    } else {
        discover_entry(input)?
    };
    let sections = read_input_sections(&unit)?;
    let id = input.display().to_string();
    let dir = if input.is_dir() {
        input.to_path_buf()
    } else {
        input
            .parent()
            .ok_or_else(|| format!("input has no parent: {}", input.display()))?
            .to_path_buf()
    };
    let spec = single_file_spec(id, input.to_path_buf(), dir, sections)?;
    Ok(resolve_case(spec, target, &BTreeMap::new(), None)?)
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
    let (header, diagnostics, frontmatter_category) = match sections.header.as_deref() {
        None => (None, Vec::new(), None),
        Some(text) => {
            let mut table: toml::Table = toml::from_str(text)
                .map_err(|error| format!("{id}: invalid header in {}: {error}", input.display()))?;
            let diagnostics = header_diagnostics(&table)
                .map_err(|reason| format!("{id}: {reason} in {}", input.display()))?;
            let frontmatter_category = table
                .get("category")
                .and_then(toml::Value::as_str)
                .map(str::to_owned);
            let header = table
                .remove("case")
                .map(toml::Value::try_into::<CaseHeader>)
                .transpose()
                .map_err(|error| format!("{id}: invalid [case] in {}: {error}", input.display()))?;
            (header, diagnostics, frontmatter_category)
        }
    };
    let header = header.unwrap_or(CaseHeader {
        group: None,
        category: None,
        domain: None,
        args: Vec::new(),
        expect: None,
        targets: BTreeMap::new(),
        default: None,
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
        targets: header.targets,
        default: header.default,
        diagnostics,
        frontmatter_category,
        sections,
    })
}

/// The reject-oracle tokens of a single-file header's top-level `diagnostics` key: the same
/// `["CODE:issue", ...]` oracle the corpus reject exempla carry and `scripta/grammar-reject-harness`
/// enforces (operator decision 2026-11-04). Storage is canonical — the wrapped and dotted shapes
/// the retired sidecars wrote are refused here rather than normalized — and duplicate tokens are
/// collapsed in first-seen order; `Err` names the file-level problem for the caller to prefix with
/// the case id.
fn header_diagnostics(table: &toml::Table) -> Result<Vec<String>, String> {
    let Some(value) = table.get("diagnostics") else {
        return Ok(Vec::new());
    };
    let raw = value.as_array().ok_or_else(|| {
        "diagnostics must be a non-empty list of \"CODE:issue\" tokens".to_owned()
    })?;
    if raw.is_empty() {
        return Err("diagnostics must be a non-empty list of \"CODE:issue\" tokens".to_owned());
    }
    let mut tokens = Vec::new();
    for entry in raw {
        let text = entry
            .as_str()
            .ok_or_else(|| format!("diagnostics entries must be strings, got {entry}"))?;
        // `CODE` is uppercase letters with optional digits (SEM010, PARSE001, CODEGEN001…),
        // and the issue is the identifier after the colon; anything else — including the
        // sidecar wrappers `error[…]` and the dotted `CODE.issue` — is refused so the key
        // stores one canonical shape.
        let Some((code, issue)) = text.split_once(':') else {
            return Err(format!(
                "diagnostics entries must be \"CODE:issue\" tokens, got {text:?}"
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
                "diagnostics entries must be \"CODE:issue\" tokens, got {text:?}"
            ));
        }
        if !tokens.iter().any(|token| token == text) {
            tokens.push(text.to_owned());
        }
    }
    Ok(tokens)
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
/// `UNAVAILABLE`, and invalid versions, manifests, cases, domains, or missing runtime directories
/// use `CONFIG`. External command-template validation remains in the external executor.
/// Unrooted input existence is deliberately not checked here.
fn load_suite(root: &Path, target: &str) -> Result<LoadedSuite, SuiteError> {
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
    // A target neither the suite nor the harness's standard set can serve is a
    // bad invocation of a valid suite, found before any case is read. The
    // built-in executors (`runner`, `clif-jit`) need no recipe; a standard
    // target the suite declares no table for resolves to a harness default
    // recipe later in this load (targets are invocation-scoped, not
    // suite-scoped, so a suite need not pin the target list it runs on).
    if !matches!(target, "runner" | "clif-jit")
        && !suite.targets.contains_key(target)
        && !standard_targets::has_default(target)
    {
        return Err(SuiteError::with_status(
            exit_status::USAGE,
            format!("suite has no [targets.{target}] recipe"),
        ));
    }
    let suite_group_target_not_applicable = suite
        .group
        .as_deref()
        .and_then(|group| suite.expectations.get(group))
        .and_then(|expectations| expectations.get(target))
        .is_some_and(|expectation| matches!(expectation.outcome, Outcome::NotApplicable));
    let suite_group = suite.group.as_deref();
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
    case_paths.sort();
    if case_paths.is_empty() {
        return Err(format!("no cases under {}", cases_root.display()).into());
    }
    if suite
        .known_results
        .as_ref()
        .is_some_and(|path| path.is_absolute())
    {
        return Err("known_results must stay relative".to_owned().into());
    }
    let overlay = CaseOverlay {
        known: suite
            .known_results
            .as_ref()
            .map(|path| KnownResults::load(&root.join(path)))
            .transpose()?,
        frontmatter_categories: !suite.domains.is_empty(),
        group: suite.group.clone(),
    };
    let mut cases = case_paths
        .iter()
        .map(|path| {
            load_case(
                path,
                &cases_root,
                target,
                &roots,
                &suite.expectations,
                &overlay,
                suite_group,
            )
        })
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
    selection::DomainTable::tag_cases(domains.as_ref(), &mut cases)?;
    // A suite table overrides the harness default whole (no field merge); the
    // default exists so a suite need not duplicate recipes for standard
    // targets. `runner` and `clif-jit` stay recipe-less built-in executors.
    let suite_recipe = suite.targets.get(target);
    // A recipe from the harness defaults is not a suite configuration: an
    // embedded_only suite may still substitute the embedded runtime for it.
    let from_default = !matches!(target, "runner" | "clif-jit") && suite_recipe.is_none();
    let recipe = if matches!(target, "runner" | "clif-jit") {
        None
    } else {
        match suite_recipe {
            Some(recipe) => Some(recipe.clone()),
            None => match standard_targets::default_recipe(target)? {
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
        // The gpu lane is not recipe-driven in the external sense; its mode
        // exists to pin that the suite really means the GPU executor.
        if target == "gpu" && recipe.mode.as_deref() != Some("gpu") {
            return Err("gpu target requires [targets.gpu] mode = \"gpu\""
                .to_owned()
                .into());
        }
        // An embedded_only suite runs the Rust lanes against the runtime
        // compiled into this binary (a self-contained checkout): it must not
        // also name a runtime path, and the embedded one must actually exist.
        if matches!(target, "rust" | "canonical") && suite.embedded_only {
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
            // The Rust lanes link every member against this runtime crate, so
            // it must be present now: a missing runtime is a configuration
            // error before any case runs, not a per-case build failure.
            if matches!(target, "rust" | "canonical") && recipe.runtime.is_none() {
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
                if matches!(target, "rust" | "canonical") && !path.join("Cargo.toml").is_file() {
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
        group_target_not_applicable: suite_group_target_not_applicable,
        recipe,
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
pub(super) fn suite_workspace(suite: &Path) -> PathBuf {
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
    faber_cli::package::cache_dir()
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
fn load_case(
    path: &Path,
    cases_root: &Path,
    target: &str,
    roots: &BTreeMap<String, PathBuf>,
    expectations: &BTreeMap<String, BTreeMap<String, TargetExpectation>>,
    overlay: &CaseOverlay,
    suite_group: Option<&str>,
) -> Result<Case, SuiteError> {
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
        return Ok(parse_case(
            &text,
            path,
            cases_root,
            target,
            roots,
            expectations,
            suite_group,
        )?);
    };
    overlay.apply(&mut spec)?;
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
    expectations: &BTreeMap<String, BTreeMap<String, TargetExpectation>>,
) -> Result<Case, String> {
    resolve_case(
        source_case_spec(source_path, cases_root)?,
        target,
        expectations,
        None,
    )
}

/// The spec of a package case: the directory `package`, beneath `cases_root`, holds a
/// `faber.toml` and is the case's input and working directory. Its entry unit's `[case]` header and
/// sections supply everything a `case.toml` would, exactly as for a bare package input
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

/// What a suite lays over its self-describing cases (single files and packages) before a pin is
/// chosen: its default expectation group, its shared known results, and the input header's own
/// `category` when the suite declares `[domains]`. A `case.toml` case carries its own pins and category and is not touched.
struct CaseOverlay {
    known: Option<KnownResults>,
    frontmatter_categories: bool,
    group: Option<String>,
}

impl CaseOverlay {
    /// Fill `spec` from the overlay. A known pin applies only to a target the case's header does
    /// not pin itself (`[case.targets.<name>]` wins).
    fn apply(&self, spec: &mut CaseSpec) -> Result<(), String> {
        if spec.group.is_none() {
            spec.group.clone_from(&self.group);
        }
        if self.frontmatter_categories && spec.category.is_none() {
            spec.category = spec.frontmatter_category.take();
        }
        if let Some(known) = &self.known
            && let Some(pins) = known.pins_for(&spec.input)?
        {
            for (target, pin) in pins {
                spec.targets
                    .entry(target.clone())
                    .or_insert_with(|| pin.clone());
            }
        }
        Ok(())
    }
}

/// Known per-target results kept in one shared file, named by a suite's `known_results`: a JSON
/// object keyed by each case input's path relative to the file's own directory, whose values are
/// `{"targets": {<target>: <pin>}}` with the pin shape of `[case.targets.<target>]`. Several suites
/// may share one file. A key that names no existing path is stale and fails the load.
struct KnownResults {
    /// Canonical directory the keys are relative to.
    dir: PathBuf,
    cases: BTreeMap<String, KnownCase>,
}

/// One case's entry in a known-results file.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct KnownCase {
    targets: BTreeMap<String, TargetExpectation>,
}

impl KnownResults {
    fn load(path: &Path) -> Result<Self, SuiteError> {
        let text = fs::read_to_string(path).map_err(|error| {
            SuiteError::with_status(
                exit_status::NO_INPUT,
                format!("cannot read {}: {error}", path.display()),
            )
        })?;
        let cases: BTreeMap<String, KnownCase> = serde_json::from_str(&text)
            .map_err(|error| format!("invalid {}: {error}", path.display()))?;
        let dir = path
            .parent()
            .and_then(|dir| fs::canonicalize(dir).ok())
            .ok_or_else(|| format!("cannot resolve the directory of {}", path.display()))?;
        if let Some(stale) = cases.keys().find(|key| !dir.join(key).exists()) {
            return Err(format!("{}: `{stale}` names no case input", path.display()).into());
        }
        Ok(Self { dir, cases })
    }

    /// The known pins of the case whose input is `input`, if the file names it.
    fn pins_for(
        &self,
        input: &Path,
    ) -> Result<Option<&BTreeMap<String, TargetExpectation>>, String> {
        let input = fs::canonicalize(input)
            .map_err(|error| format!("cannot resolve {}: {error}", input.display()))?;
        let Ok(relative) = input.strip_prefix(&self.dir) else {
            return Ok(None);
        };
        let key = relative.to_string_lossy().replace('\\', "/");
        Ok(self.cases.get(&key).map(|case| &case.targets))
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
fn parse_case(
    text: &str,
    manifest_path: &Path,
    cases_root: &Path,
    target: &str,
    roots: &BTreeMap<String, PathBuf>,
    expectations: &BTreeMap<String, BTreeMap<String, TargetExpectation>>,
    suite_group: Option<&str>,
) -> Result<Case, String> {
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
    resolve_case(
        CaseSpec {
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
            targets: manifest.targets,
            default: None,
            diagnostics: Vec::new(),
            frontmatter_category: None,
            sections,
        },
        target,
        expectations,
        suite_group,
    )
}

/// Choose the pin for `target`, merge the oracle, validate the pin, and build the `Case`.
///
/// Pin precedence is the case's own target pin, its `runner` pin for `clif-jit`, its default pin
/// (single-file cases only), the header `diagnostics` reject oracle (single-file cases only), the
/// group's target pin, then the group's runner pin for `clif-jit`. Pins are chosen whole, not
/// merged; only base and target `expect` tables merge field by field. A single-file case with no
/// pin and no `diagnostics` key is an ordinary `pass`. The input's sections supply stdin and the
/// stdout/stderr oracles; a stream with no section is not compared, so a pass with no sections
/// needs only a clean exit.
///
/// # Errors
///
/// Returns a message for absent target pins (not for single-file cases), unsupported
/// outcomes/phases/oracles, or zero timeouts.
fn resolve_case(
    spec: CaseSpec,
    target: &str,
    expectations: &BTreeMap<String, BTreeMap<String, TargetExpectation>>,
    suite_group: Option<&str>,
) -> Result<Case, String> {
    let CaseSpec {
        id,
        input,
        dir,
        rooted,
        single_file,
        group,
        category,
        domain,
        args,
        expect: base_expect,
        mut targets,
        default,
        diagnostics,
        frontmatter_category: _,
        sections,
    } = spec;
    let group_expectation = group
        .as_deref()
        .and_then(|group| expectations.get(group))
        .and_then(|group| {
            group.get(target).or_else(|| {
                (target == "clif-jit")
                    .then(|| group.get("runner"))
                    .flatten()
            })
        })
        .cloned();
    let case_expectation = targets
        .remove(target)
        .or_else(|| {
            // The `clif-jit` lane judges the runner's own expectations: a case
            // without a `clif-jit` pin falls back to its `runner` pin.
            (target == "clif-jit")
                .then(|| targets.remove("runner"))
                .flatten()
        })
        .or(default)
        .or_else(|| {
            // A single-file case whose header declares a `diagnostics` reject
            // oracle carries its expectation in the file itself (operator
            // decision 2026-11-04): refused with every token is the only pass.
            // An explicit pin above still wins, so the key is the case's default
            // rather than an override.
            (!diagnostics.is_empty()).then(|| TargetExpectation {
                outcome: Outcome::KnownFail,
                phase: Some("run".to_owned()),
                failure_kind: None,
                observed_exit: None,
                args: None,
                device_mode: None,
                diagnostic_contains: None,
                reason: None,
                expect: None,
                timeout_secs: None,
                known_fail_why: None,
                rejects: true,
                reject_tokens: diagnostics.clone(),
            })
        });
    let inherits_suite_group_not_applicable = case_expectation.is_none()
        && suite_group.is_some_and(|suite_group| group.as_deref() == Some(suite_group))
        && group_expectation
            .as_ref()
            .is_some_and(|expectation| matches!(expectation.outcome, Outcome::NotApplicable));
    let expectation = case_expectation
        .or(group_expectation)
        .or_else(|| single_file.then(TargetExpectation::pass));
    let Some(mut expectation) = expectation else {
        return Err(format!(
            "{id}: target {target} has no expectation from the case or group"
        ));
    };
    if matches!(expectation.outcome, Outcome::Rejects) {
        // `rejects` shares the known-fail machinery (a pinned diagnostic, an
        // unexpected pass is a failure) but keeps its own label in reports.
        expectation.rejects = true;
        expectation.outcome = Outcome::KnownFail;
    }
    // `known_fail_why` exists so a worklist entry carries its justification
    // in the manifest; it is only meaningful on a genuine known-fail pin.
    if expectation.rejects && expectation.known_fail_why.is_some() {
        return Err(format!(
            "{id}: known_fail_why is not allowed on a rejects case; a rejection needs no reason"
        ));
    }
    if !expectation.rejects
        && !matches!(expectation.outcome, Outcome::KnownFail)
        && expectation.known_fail_why.is_some()
    {
        return Err(format!(
            "{id}: known_fail_why is only allowed on a known-fail case"
        ));
    }
    if expectation
        .known_fail_why
        .as_deref()
        .is_some_and(|why| why.trim().is_empty())
    {
        return Err(format!("{id}: known_fail_why must not be empty"));
    }
    if expectation.device_mode.is_some() && !runs_program_in_memory(target) {
        return Err(format!(
            "{id}: device_mode is supported only by the runner and clif-jit targets"
        ));
    }
    let target_expect = expectation.expect.clone();
    let has_base_expect = base_expect.is_some();
    let has_target_expect = target_expect.is_some();
    let base_values = base_expect.unwrap_or_default();
    let target_values = target_expect.unwrap_or_default();
    let mut file_oracles = target_values
        .files
        .clone()
        .or_else(|| base_values.files.clone())
        .unwrap_or_default();
    validate_file_oracles(&id, &mut file_oracles)?;
    let case_args = expectation.args.clone().unwrap_or(args);
    validate_file_arguments(&id, &case_args, &file_oracles)?;
    let expect = if rooted
        || has_base_expect
        || has_target_expect
        || matches!(expectation.outcome, Outcome::Pass)
        || sections.stdout.is_some()
        || sections.stderr.is_some()
        || !file_oracles.is_empty()
    {
        // Each target field inherits its base counterpart when omitted; only absence from both
        // layers selects a default. An oracle object also distinguishes a rooted or passing case
        // with default exit 0 from a non-rooted failure pin with no output assertions at all.
        Some(Expected {
            exit: target_values.exit.or(base_values.exit).unwrap_or(0),
            exit_nonzero: target_values
                .exit_nonzero
                .or(base_values.exit_nonzero)
                .unwrap_or(false),
            stdout: sections.stdout,
            stderr: sections.stderr,
            stdout_contains: target_values
                .stdout_contains
                .or(base_values.stdout_contains),
            stderr_contains: target_values
                .stderr_contains
                .or(base_values.stderr_contains),
            check_only: target_values
                .check_only
                .or(base_values.check_only)
                .unwrap_or(false),
        })
    } else {
        None
    };
    if expectation.observed_exit.is_some()
        && (!matches!(expectation.outcome, Outcome::KnownFail)
            || expectation.phase.as_deref() != Some("run")
            || expectation.failure_kind.as_deref() != Some("exit-mismatch")
            || expect.as_ref().is_none_or(|item| {
                item.exit_nonzero
                    || Some(item.exit) == expectation.observed_exit
                    || item.stderr_contains.as_ref().is_none_or(String::is_empty)
            }))
    {
        return Err(format!(
            "{id}: observed_exit requires a known-fail exit-mismatch run pin with a different expected exit and stderr diagnostic"
        ));
    }
    match expectation.outcome {
        Outcome::KnownFail if !expectation.reject_tokens.is_empty() => {
            // The synthesized header `diagnostics` oracle requires every issue token. An optional
            // case-level stderr fragment further pins the rendered explanation for that issue.
            // The pin is built here, not read, so its shape needs no further admission.
        }
        Outcome::KnownFail
            if !(matches!(expectation.phase.as_deref(), Some("emit" | "build" | "run"))
                || (target == "canonical" && expectation.phase.as_deref() == Some("format")))
                || (runs_program_in_memory(target)
                    && expectation.phase.as_deref() != Some("run"))
                || !matches!(
                    expectation.failure_kind.as_deref().unwrap_or("diagnostic"),
                    "diagnostic"
                        | "stdout-mismatch"
                        | "stderr-mismatch"
                        | "nonzero-exit"
                        | "exit-mismatch"
                        | "timeout"
                )
                || (expectation.failure_kind.as_deref() == Some("timeout")
                    && (expectation.phase.as_deref() != Some("run")
                        || expectation.timeout_secs.is_none()
                        || expectation.diagnostic_contains.is_some()
                        || expectation.expect.as_ref().is_some_and(|item| {
                            item.stdout_contains.is_some() || item.stderr_contains.is_some()
                        })))
                || (expectation.failure_kind.as_deref() == Some("stdout-mismatch")
                    && (expectation.phase.as_deref() != Some("run")
                        || expect.as_ref().is_none_or(|item| item.stdout.is_none())))
                || (expectation.failure_kind.as_deref() == Some("stderr-mismatch")
                    && (expectation.phase.as_deref() != Some("run")
                        || expect.as_ref().is_none_or(|item| item.stderr.is_none())))
                || (expectation.failure_kind.as_deref() == Some("nonzero-exit")
                    && (expectation.phase.as_deref() != Some("run")
                        || expect.as_ref().is_none_or(|item| !item.exit_nonzero)))
                || (expectation.failure_kind.as_deref() == Some("exit-mismatch")
                    && (expectation.phase.as_deref() != Some("run")
                        || expect
                            .as_ref()
                            .is_none_or(|item| item.exit == 0 || item.exit_nonzero)))
                || (!matches!(
                    expectation.failure_kind.as_deref(),
                    Some(
                        "stdout-mismatch"
                            | "stderr-mismatch"
                            | "nonzero-exit"
                            | "exit-mismatch"
                            | "timeout"
                    )
                ) && expectation
                    .diagnostic_contains
                    .as_ref()
                    .is_none_or(String::is_empty)) =>
        {
            return Err(format!(
                "{id}: known-fail requires a supported phase and a stable diagnostic, stdout/stderr-mismatch, nonzero-exit, exit-mismatch oracle or timeout oracle; timeout requires a run phase, timeout_secs, and no diagnostic/output oracles"
            ));
        }
        Outcome::Pass
            if expectation.phase.as_deref() == Some("emit")
                && expect
                    .as_ref()
                    .is_some_and(|item| item.exit != 0 || item.exit_nonzero)
                && expectation
                    .diagnostic_contains
                    .as_ref()
                    .is_none_or(String::is_empty) =>
        {
            // A pass pin may expect the emit itself to be refused (a nonzero
            // exit) — an "expected rejection" written as a pass because the
            // tested behavior is the compiler's answer — but then the refusal
            // must be identified by a fragment, not merely observed.
            return Err(format!(
                "{id}: an expected emit rejection requires nonzero expect.exit and diagnostic_contains"
            ));
        }
        Outcome::Pass
            if expectation.phase.is_some()
                && !matches!(expectation.phase.as_deref(), Some("emit" | "run")) =>
        {
            // A passing case can only be observed where a pass is judged: the
            // emit or the run. Build and format phases exist for failures.
            return Err(format!("{id}: passing case has unsupported phase"));
        }
        Outcome::Pass
            if !single_file
                && !matches!(target, "roundtrip" | "mir" | "gpu")
                && expectation.phase.as_deref() != Some("emit")
                && expect.as_ref().is_some_and(|item| {
                    item.stdout.is_none()
                        && item.stderr.is_none()
                        && item.stdout_contains.is_none()
                        && item.stderr_contains.is_none()
                        && file_oracles.is_empty()
                        && !item.check_only
                }) =>
        {
            // A directory case that runs must assert something about the run — a
            // section, a fragment or `check_only` — otherwise a silent wrong program
            // would pass. The lanes that never run the program (`roundtrip`,
            // `mir`, `gpu`) are exempt: they have no output to assert. A single-file
            // case is exempt too: its file is the whole case, and an empty file
            // header says outright that only a clean exit is asked.
            return Err(format!(
                "{id}: execution pass without output assertions must set expect.check_only = true"
            ));
        }
        Outcome::NotApplicable if expectation.reason.as_ref().is_none_or(String::is_empty) => {
            // The reason is the whole content of a not-applicable row; without
            // one, the skip is indistinguishable from a forgotten pin.
            return Err(format!("{id}: not-applicable requires a reason"));
        }
        _ => {}
    }
    check_executor_support(&id, target, &expectation)?;
    // A case's `+++ faber test` section runs on the reference runner only (`faber test`); the
    // other lanes prove the program's output. A refused case can never reach its tests, so a
    // reject oracle beside a test section is a malformed case, not a silent skip.
    if sections.has_tests && (expectation.rejects || !diagnostics.is_empty()) {
        return Err(format!(
            "{id}: a case refused by its reject oracle cannot carry a +++ faber test section: its tests could never run"
        ));
    }
    let mut expectation = expectation;
    if sections.test_only && target != "runner" && expectation.outcome.judged().is_some() {
        expectation.outcome = Outcome::NotApplicable;
        expectation.reason = Some("test-only case: its tests run on the runner target".to_owned());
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
        inherits_suite_group_not_applicable,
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
    })
}

/// Targets whose corpus lane runs the case's program in memory through this
/// faber binary: the interpreter (`runner`) and the Cranelift JIT
/// (`clif-jit`), which judges the runner's own expectations. Both take
/// runner-shaped pins: a run-phase outcome judged from the run itself.
fn runs_program_in_memory(target: &str) -> bool {
    matches!(target, "runner" | "clif-jit")
}

/// Reject pin shapes explicitly unsupported by a built-in executor, returning a case-labelled
/// message without printing. Not-applicable pins bypass these phase/oracle restrictions. This is
/// an additional admission check, not complete recipe-mode validation: the external executor
/// validates its own mode and commands when dispatched.
fn check_executor_support(
    id: &str,
    target: &str,
    expectation: &TargetExpectation,
) -> Result<(), String> {
    let kind = expectation.failure_kind.as_deref().unwrap_or("diagnostic");
    let phase = expectation.phase.as_deref();
    let unsupported = |what: &str| Err(format!("{id}: target {target} cannot judge {what}"));
    match (target, expectation.outcome) {
        (_, Outcome::NotApplicable) => Ok(()),
        // The header `diagnostics` oracle is not a written pin: it applies to every
        // target the invocation names (targets are invocation-scoped), so the
        // per-lane phase restrictions written pins satisfy do not gate it here.
        (_, Outcome::KnownFail) if !expectation.reject_tokens.is_empty() => Ok(()),
        ("runner" | "clif-jit", Outcome::KnownFail)
            if matches!(kind, "nonzero-exit" | "exit-mismatch") =>
        {
            unsupported(&format!("failure_kind {kind}"))
        }
        ("runner" | "clif-jit", Outcome::Pass) if !matches!(phase, None | Some("run")) => {
            unsupported("a passing case with a phase other than run")
        }
        ("canonical" | "gpu", Outcome::KnownFail) if kind != "diagnostic" => unsupported(&format!(
            "failure_kind {kind}; only diagnostic is supported"
        )),
        ("canonical", Outcome::KnownFail) if phase == Some("run") => {
            unsupported("a known failure in the run phase; only passing run pins are supported")
        }
        ("gpu", Outcome::KnownFail) if phase != Some("emit") => {
            unsupported("a known failure outside the emit phase")
        }
        _ => Ok(()),
    }
}

/// Validate SHA-256 file expectations and their relative output paths.
fn validate_file_oracles(id: &str, oracles: &mut [FileOracle]) -> Result<(), String> {
    let mut seen = Vec::new();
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
        if seen.iter().any(|path| path == &oracle.path) {
            return Err(format!(
                "{id}: duplicate file oracle path {}",
                oracle.path.display()
            ));
        }
        seen.push(oracle.path.clone());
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
/// or malformed file-argument placeholders before execution.
fn validate_file_arguments(
    id: &str,
    args: &[String],
    oracles: &[FileOracle],
) -> Result<(), String> {
    for arg in args {
        if arg.contains("{file:") {
            let Some(path) = arg
                .strip_prefix("{file:")
                .and_then(|value| value.strip_suffix('}'))
            else {
                return Err(format!("{id}: malformed file argument placeholder {arg:?}"));
            };
            if !oracles.iter().any(|oracle| oracle.path == Path::new(path)) {
                return Err(format!(
                    "{id}: file argument {arg:?} has no matching [expect].files oracle"
                ));
            }
        }
    }
    for oracle in oracles {
        let placeholder = format!("{{file:{}}}", oracle.path.display());
        if !args.iter().any(|arg| arg == &placeholder) {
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

/// Arguments after the `faber` executable for one runner-target case.
///
/// The runner forwards a case's optional `[targets.runner].device_mode` to compiler invocations;
/// absent that setting, the CLI's explicit-mode default is left intact.
pub(super) fn runner_run_args(case: &Case) -> Vec<String> {
    runner_run_args_with_output_dir(case, None)
}

fn runner_run_args_with_output_dir(case: &Case, output_dir: Option<&Path>) -> Vec<String> {
    let mut args = vec![
        "run".to_owned(),
        "--device".to_owned(),
        "reference".to_owned(),
    ];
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
pub(in crate::commands::corpus) fn program_args(
    case: &Case,
    output_dir: Option<&Path>,
) -> Vec<String> {
    case.args
        .iter()
        .map(|arg| {
            let Some(directory) = output_dir else {
                return arg.clone();
            };
            case.file_oracles
                .iter()
                .find(|oracle| file_argument(oracle) == *arg)
                .map(|oracle| directory.join(&oracle.path).display().to_string())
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
pub(in crate::commands::corpus) struct FileOutputs(Option<tempfile::TempDir>);

impl FileOutputs {
    /// Create the output directory for one run of `case`.
    ///
    /// # Errors
    ///
    /// Returns a case-row reason when the directory or an oracle's parent cannot be created.
    pub(in crate::commands::corpus) fn prepare(case: &Case) -> Result<Self, String> {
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
    pub(in crate::commands::corpus) fn dir(&self) -> Option<&Path> {
        self.0.as_ref().map(tempfile::TempDir::path)
    }

    /// The case's program arguments with oracle placeholders resolved in this directory.
    pub(in crate::commands::corpus) fn args(&self, case: &Case) -> Vec<String> {
        program_args(case, self.dir())
    }

    /// Check the written files after a judged run. Only a `pass` is rechecked: a failing or
    /// expected-fail verdict already says the run did not produce its oracle output.
    pub(in crate::commands::corpus) fn judge(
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
            crate::cli::DeviceMode::Explicit => "explicit".to_owned(),
            crate::cli::DeviceMode::Eligible => "eligible".to_owned(),
        });
    }
}

/// Execute one case through a `faber run --device reference` child and judge it.
///
/// Opens stdin before launching the child with `Case::dir` as cwd and the run bound; an unreadable
/// stdin fixture produces a `fail` row, not a suite-load error. Not-applicable pins skip
/// fixture reads and execution. A `check_only` no-entry refusal may take the library-shaped
/// check/lower detour. Completed children carry replay argv and cwd; early fixture/child errors
/// use `case_error` and do not carry a command. The fallback records its command/exit separately,
/// and its time is included in `compare`, not `run`. This returns a JSON value without printing
/// or exiting; rejected pins are relabelled after known-failure judging.
fn run_case(case: &Case, faber: &Path) -> Value {
    let started = Instant::now();
    let Some(outcome) = case.target.outcome.judged() else {
        return json!({
            "schema": 1, "type": "case", "case": case.id, "target": "runner",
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
            "schema": 1, "type": "case", "case": case.id, "target": "runner",
            "status": "pass", "reason": null, "phase": "test",
        });
        test_section::fold(&mut row, test_section::run(case, faber));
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
    let read_ms = ms(reading);
    let run_args = runner_run_args_with_output_dir(case, file_output.dir());
    let mut argv = vec![faber.display().to_string()];
    argv.extend(run_args.iter().cloned());
    let mut command = Command::new(faber);
    command.args(&run_args).current_dir(&case.dir);
    let running = Instant::now();
    let output = match run_bounded(&mut command, stdin, case.timeout) {
        Ok(output) => output,
        Err(error) if error.is_timeout() => {
            let (status, reason) = judge_run_timeout(case, error.describe("runner"));
            return json!({
                "schema": 1, "type": "case", "case": case.id, "target": "runner",
                "status": status, "phase": "run", "reason": reason,
                "timing_ms": {"read": read_ms, "run": ms(running), "compare": 0.0, "total": ms(started)}
            });
        }
        Err(error) => return case_error(case, &error.describe("runner"), started),
    };
    let run_ms = ms(running);
    let comparing = Instant::now();
    // A library-shaped case has no entry function, so the runner has nothing to
    // start from. Its standard is the runner's equivalent of "it builds": the
    // program checks and lowers to valid MIR, judged from `check --lower`.
    let library = if is_library_shaped(case, &output) {
        let lower_args = runner_lower_args(case);
        let mut lower = Command::new(faber);
        lower.args(&lower_args).current_dir(&case.dir);
        Some(match run_bounded(&mut lower, Stdio::null(), case.timeout) {
            Ok(lowered) => (lower_args, lowered),
            Err(error) => return case_error(case, &error.describe("runner"), started),
        })
    } else {
        None
    };
    let (status, reason) = match (&library, outcome) {
        (Some((_, lowered)), Judged::Pass) => judge_lower_pass(lowered),
        (Some((_, lowered)), Judged::KnownFail) => {
            let (status, reason) = judge_known_fail(case, expected_stdout.as_ref(), lowered);
            (case.relabel_expected_fail(status), reason)
        }
        (None, Judged::Pass) => judge_pass(
            case,
            expected_stdout.as_ref(),
            expected_stderr.as_ref(),
            &output,
        ),
        (None, Judged::KnownFail) => {
            let (status, reason) = judge_known_fail(case, expected_stdout.as_ref(), &output);
            (case.relabel_expected_fail(status), reason)
        }
    };
    let (status, reason) = file_output.judge(case, status, reason);
    let compare_ms = ms(comparing);
    let mut row = json!({
        "schema": 1,
        "type": "case",
        "case": case.id,
        "target": "runner",
        "status": status,
        "reason": reason,
        "command": {"argv": argv, "cwd": case.dir},
        "exit": output.status.code(),
        "timing_ms": {"read": read_ms, "run": run_ms, "compare": compare_ms, "total": ms(started)}
    });
    if let Some((lower_args, lowered)) = &library {
        let mut lower_argv = vec![faber.display().to_string()];
        lower_argv.extend(lower_args.iter().cloned());
        row["phase"] = json!("lower");
        row["lower_command"] = json!({"argv": lower_argv, "cwd": case.dir});
        row["lower_exit"] = json!(lowered.status.code());
    }
    if run_tests {
        test_section::fold(&mut row, test_section::run(case, faber));
        row["timing_ms"]["total"] = json!(ms(started));
    }
    row
}

/// Arguments after the `faber` executable for the library-shaped standard: check the
/// program and lower it to validated MIR without executing anything.
pub(super) fn runner_lower_args(case: &Case) -> Vec<String> {
    let mut args = vec![
        "check".to_owned(),
        "--lower".to_owned(),
        "--target".to_owned(),
        "runner".to_owned(),
    ];
    append_device_mode_args(&mut args, case);
    args.push(case.input.display().to_string());
    args
}

pub(super) fn is_check_only_library_candidate(case: &Case) -> bool {
    !case.target.rejects && case.expect.as_ref().is_some_and(|item| item.check_only)
}

/// Detect a failed runner invocation containing the no-entry diagnostic when `check_only` permits
/// a lower-only verdict. The runner is the compiler-backed probe: unlike external target output,
/// its refusal is produced after MIR compilation and is independent of the target's error text.
/// `rejects` pins are excluded because their refusal itself must be judged, not replaced with a
/// successful lowering check.
pub(super) fn is_library_shaped(case: &Case, output: &Output) -> bool {
    is_check_only_library_candidate(case)
        && !output.status.success()
        && String::from_utf8_lossy(&output.stderr).contains(radix_mir::names::NO_ENTRY_FUNCTION)
}

/// The library-shaped standard: a case that checks must also lower. `check --lower`
/// exits zero only when analysis passed and the MIR validator accepted the lowering. This judge
/// deliberately inspects only status; it does not compare the original run's output or its oracle.
pub(super) fn judge_lower_pass(lowered: &Output) -> (&'static str, Option<String>) {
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
fn compare_file_oracles(oracles: &[FileOracle], output_dir: &Path) -> Option<String> {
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
    if expected.exit == 0 {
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
    } else if expected
        .stderr_contains
        .as_ref()
        .is_some_and(|fragment| !String::from_utf8_lossy(&output.stderr).contains(fragment))
    {
        Some("stderr diagnostic mismatch".to_owned())
    } else {
        None
    }
}

fn without_engine_route_lines(stderr: &[u8]) -> Vec<u8> {
    let mut filtered = Vec::with_capacity(stderr.len());
    for line in stderr.split_inclusive(|byte| *byte == b'\n') {
        if !line.starts_with(b"engine: ") && !line.starts_with(b"kernels: ") {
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
pub(super) fn judge_reject_tokens(
    case: &Case,
    output: &Output,
) -> Option<(&'static str, Option<String>)> {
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

/// Judge a reject oracle against diagnostics already summarized by an in-process compiler path.
fn judge_reject_diagnostics(
    case: &Case,
    succeeded: bool,
    diagnostics: &str,
    stderr: &str,
) -> Option<(&'static str, Option<String>)> {
    let tokens = &case.target.reject_tokens;
    if tokens.is_empty() {
        return None;
    }
    if succeeded {
        return Some((
            "fail",
            Some("unexpected pass; the diagnostics oracle was not rejected".to_owned()),
        ));
    }
    let missing: Vec<&str> = tokens
        .iter()
        .map(String::as_str)
        .filter(|token| !diagnostics.contains(*token))
        .collect();
    if !missing.is_empty() {
        return Some((
            "fail",
            Some(format!(
                "reject diagnostic token(s) missing: {}",
                missing.join(", ")
            )),
        ));
    }
    if let Some(fragment) = case
        .expect
        .as_ref()
        .and_then(|expected| expected.stderr_contains.as_deref())
        && !stderr.contains(fragment)
    {
        return Some((
            "fail",
            Some(format!("reject stderr fragment missing: {fragment}")),
        ));
    }
    Some((case.relabel_expected_fail("expected-fail"), None))
}

/// Judge a known-fail or rejects pin on a lane whose child is this same
/// faber binary (`runner`, `clif-jit`): stdout/stderr mismatch pins compare the
/// corresponding golden while diagnostic pins match a stderr fragment. An
/// unexpected match or changed diagnostic fails the case — the pin is stale
/// and must be updated, not silently retired.
fn judge_known_fail(
    case: &Case,
    expected_stdout: Option<&Golden>,
    output: &Output,
) -> (&'static str, Option<String>) {
    if case.target.failure_kind.as_deref() == Some("timeout") {
        return (
            "fail",
            Some("unexpected pass; update target expectation".to_owned()),
        );
    }
    if let Some(judged) = judge_reject_tokens(case, output) {
        return judged;
    }
    if case.target.failure_kind.as_deref() == Some("stdout-mismatch") {
        let expected = match case.expected() {
            Ok(expected) => expected,
            Err(reason) => return ("fail", Some(reason)),
        };
        let differs = expected_stdout.is_some_and(|golden| !golden.stdout_matches(&output.stdout));
        if !exit_matches(expected, &output.status) {
            (
                "fail",
                Some(format!(
                    "exit mismatch: {}",
                    render_exit_mismatch(expected, &output.status)
                )),
            )
        } else if differs {
            ("expected-fail", None)
        } else {
            (
                "fail",
                Some("unexpected output match; update target expectation".to_owned()),
            )
        }
    } else if case.target.failure_kind.as_deref() == Some("stderr-mismatch") {
        let expected = match case.expected() {
            Ok(expected) => expected,
            Err(reason) => return ("fail", Some(reason)),
        };
        let differs = expected.stderr.as_ref().is_some_and(|fixture| {
            !fixture
                .read()
                .stderr_matches(&without_engine_route_lines(&output.stderr))
        });
        if !exit_matches(&expected, &output.status) {
            (
                "fail",
                Some(format!(
                    "exit mismatch: {}",
                    render_exit_mismatch(&expected, &output.status)
                )),
            )
        } else if differs {
            ("expected-fail", None)
        } else {
            (
                "fail",
                Some("unexpected stderr match; update target expectation".to_owned()),
            )
        }
    } else {
        let fragment = match case.known_fragment() {
            Ok(fragment) => fragment,
            Err(reason) => return ("fail", Some(reason)),
        };
        if output.status.success() {
            (
                "fail",
                Some("unexpected pass; update target expectation".to_owned()),
            )
        } else if !String::from_utf8_lossy(&output.stderr).contains(fragment) {
            ("fail", Some("known failure diagnostic changed".to_owned()))
        } else {
            ("expected-fail", None)
        }
    }
}

pub(in crate::commands::corpus) fn judge_run_timeout(
    case: &Case,
    timeout_reason: String,
) -> (&'static str, Option<String>) {
    if matches!(case.target.outcome, Outcome::KnownFail)
        && case.target.failure_kind.as_deref() == Some("timeout")
    {
        (
            "expected-fail",
            Some(
                case.target
                    .known_fail_why
                    .clone()
                    .unwrap_or_else(|| "the pinned run timeout was reproduced".to_owned()),
            ),
        )
    } else {
        ("fail", Some(timeout_reason))
    }
}

/// Judge a known-fail pin after running its program. The run-oracle failure kinds are
/// judged here; `None` leaves diagnostic-fragment classification to the caller. Sanitizer
/// reports and explicit observed-exit assertions are checked before the failure kind.
/// Shared by the Rust and external executors after they run a built program; compares the
/// case's section goldens for output-based kinds. Returned `expected-fail`
/// statuses still need `Case::relabel_expected_fail` when the pin originated as `rejects`.
fn judge_known_run_kind(case: &Case, output: &Output) -> Option<(&'static str, Option<String>)> {
    if case.target.failure_kind.as_deref() == Some("timeout") {
        return Some((
            "fail",
            Some("unexpected pass; update target expectation".to_owned()),
        ));
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    if sanitizer_report(&stderr) {
        return Some(("fail", Some("sanitizer report on stderr".to_owned())));
    }
    if let Some(judged) = judge_reject_tokens(case, output) {
        return Some(judged);
    }
    if let Some(expected_exit) = case.target.observed_exit {
        let observed_exit_expectation = Expected {
            exit: expected_exit,
            exit_nonzero: false,
            stdout: None,
            stderr: None,
            stdout_contains: None,
            stderr_contains: None,
            check_only: false,
        };
        if !exit_matches(&observed_exit_expectation, &output.status) {
            return Some((
                "fail",
                Some(format!(
                    "known observed exit changed: {}",
                    render_exit_mismatch(&observed_exit_expectation, &output.status)
                )),
            ));
        }
    }
    match case.target.failure_kind.as_deref() {
        Some("stderr-mismatch") => {
            let expected = match case.expected() {
                Ok(expected) => expected,
                Err(reason) => return Some(("fail", Some(reason))),
            };
            if !exit_matches(&expected, &output.status) {
                return Some((
                    "fail",
                    Some(format!(
                        "exit mismatch: {}",
                        render_exit_mismatch(&expected, &output.status)
                    )),
                ));
            }
            let Some(fixture) = expected.stderr.as_ref() else {
                return Some((
                    "fail",
                    Some(format!("{}: stderr-mismatch has no stderr golden", case.id)),
                ));
            };
            let golden = fixture.read();
            Some(
                if golden.stderr_matches(&without_engine_route_lines(&output.stderr)) {
                    (
                        "fail",
                        Some("unexpected stderr match; update target expectation".to_owned()),
                    )
                } else {
                    ("expected-fail", None)
                },
            )
        }
        Some("stdout-mismatch") => {
            let expected = match case.expected() {
                Ok(expected) => expected,
                Err(reason) => return Some(("fail", Some(reason))),
            };
            if !exit_matches(expected, &output.status) {
                return Some((
                    "fail",
                    Some(format!(
                        "exit mismatch: {}",
                        render_exit_mismatch(expected, &output.status)
                    )),
                ));
            }
            let Some(fixture) = expected.stdout.as_ref() else {
                return Some((
                    "fail",
                    Some(format!("{}: stdout-mismatch has no stdout golden", case.id)),
                ));
            };
            let golden = fixture.read();
            Some(if golden.stdout_matches(&output.stdout) {
                (
                    "fail",
                    Some("unexpected output match; update target expectation".to_owned()),
                )
            } else {
                ("expected-fail", None)
            })
        }
        Some("nonzero-exit") => {
            let expected = match case.expected() {
                Ok(expected) => expected,
                Err(reason) => return Some(("fail", Some(reason))),
            };
            Some(if exit_matches(expected, &output.status) {
                ("expected-fail", None)
            } else {
                (
                    "fail",
                    Some(format!(
                        "known nonzero exit changed: {}",
                        render_exit_mismatch(expected, &output.status)
                    )),
                )
            })
        }
        Some("exit-mismatch") => {
            let expected = match case.expected() {
                Ok(expected) => expected,
                Err(reason) => return Some(("fail", Some(reason))),
            };
            if exit_matches(expected, &output.status) {
                return Some((
                    "fail",
                    Some("unexpected exit match; update target expectation".to_owned()),
                ));
            }
            let stdout = expected.stdout.as_ref().map(Fixture::read);
            let stderr = expected.stderr.as_ref().map(Fixture::read);
            if let Some(reason) =
                judge_output_expectations(expected, stdout.as_ref(), stderr.as_ref(), output)
            {
                return Some(("fail", Some(reason)));
            }
            Some(("expected-fail", None))
        }
        _ => None,
    }
}

/// Recognize common sanitizer markers as disqualifying output for a known run failure.
/// This is a substring filter over stderr, not a parser or an exhaustive detector; it prevents a
/// memory/undefined-behavior report from accidentally satisfying an unrelated failure pin.
fn sanitizer_report(stderr: &str) -> bool {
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
        "schema": 1, "type": "case", "case": case.id, "target": "runner",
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
fn fail_software(message: &str) -> ! {
    fail_with(exit_status::SOFTWARE, message)
}
