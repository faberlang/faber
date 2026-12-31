//! Harness-level default recipes for the standard corpus targets.
//!
//! Targets are invocation-scoped, not suite-scoped (operator decision
//! 2026-11-04): `faber corpus <suite> --target <t>` names the target, and a
//! suite does not pin a target list. When the suite's `corpus.toml` declares no
//! `[targets.<name>]` table for the selected target, the recipes here serve it,
//! so an extracted or focused suite runs on every standard target without
//! duplicating recipe tables. A suite table remains an override and wins whole:
//! no field of it is merged with a default.
//!
//! Runtime paths resolve from the build checkout when it still stands beside
//! the binary (`CARGO_MANIFEST_DIR/../..`, baked at compile time, so a worktree
//! serves its own runtimes) and from the embedded runtime cache otherwise —
//! the same preference the other native builders apply to their support sources.
//! These are the recipes the corpus suites run on (the reference, product and
//! simulation suites carry no recipe tables of their own). External emitter
//! plugin targets (`go`, `swift`, `c`, `ts`, and `rust` when built without the
//! `corpus-rust` workspace runner) default to `product = true` recipes that
//! invoke `faber build -t <target>`. `clif` uses the checkout's `runtime/clif`
//! and `scripta/clif-link` inside a build checkout, falls back to the embedded
//! `prebuilt-clif-runtime` product build when installed away from a checkout,
//! and refuses only when neither is present.
//!
//! Construction only builds recipes and resolves paths; it launches nothing,
//! and the parent loader still checks configured runtimes exist before a case
//! runs. Command templates use the external lane's placeholders (`{suite}`,
//! `{runtime}`, `{workspace}`, `{case_dir}`, `{source}`, `{artifact}`), with
//! checkout-only assets substituted as absolute paths at construction.

use super::SuiteTarget;
use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};

/// The invocation-scoped standard target set: every target the harness can
/// serve without a suite recipe. `runner` and `clif-jit` are built-in executors
/// that need no recipe at all, so they are not listed here.
pub(super) const STANDARD_TARGETS: &[&str] = &[
    "rust",
    "canonical",
    "go",
    "ts",
    "python",
    "wasm",
    "clif",
    "isa",
    "sexp",
    "c",
    "swift",
    "roundtrip",
    "mir",
];

/// Explicitly opt-in targets served without a suite recipe when named via
/// `--target <name>`. Excluded from `STANDARD_TARGETS` and default corpus legs
/// until separately promoted by the operator.
pub(super) const OPT_IN_TARGETS: &[&str] = &["llvm"];

/// Whether `target` is a standard target the harness can serve by default.
pub(super) fn has_default(target: &str) -> bool {
    STANDARD_TARGETS.contains(&target)
}

/// Whether `target` is an explicitly opt-in target the harness can serve.
pub(super) fn has_opt_in(target: &str) -> bool {
    OPT_IN_TARGETS.contains(&target)
}

/// Whether `target`'s default or opt-in recipe requires an installed
/// `faber-emit-<target>` external emitter plugin, so `cmd_corpus` can fail
/// fast with `UNAVAILABLE` before staging any cases.
pub(super) fn requires_external_emitter(target: &str) -> bool {
    match target {
        "go" | "swift" | "c" | "ts" | "python" | "wasm" | "isa" | "llvm" => true,
        #[cfg(not(feature = "corpus-rust"))]
        "rust" => true,
        _ => false,
    }
}

/// The harness recipe for an explicitly opt-in target under `profile`.
/// Returns `None` for targets outside `OPT_IN_TARGETS`.
pub(super) fn opt_in_recipe(target: &str, profile: RecipeProfile) -> Option<SuiteTarget> {
    let release = profile == RecipeProfile::Release;
    match target {
        "llvm" => Some(plugin_product_recipe("llvm", "o", release)),
        _ => None,
    }
}

/// Build profile selected for harness-level default recipes.
///
/// `Correctness` keeps sanitizer instrumentation on C and debug profiles on
/// Rust/Swift; `Release` builds optimized binaries for timing (`faber corpus --release`
/// and `faber perf`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RecipeProfile {
    Correctness,
    Release,
}

/// The harness default recipe for `target` under the chosen build profile,
/// resolving runtimes from this binary's build checkout or embedded cache.
/// `Ok(None)` names a non-standard target; `Err` names a standard target whose
/// default needs assets this host cannot provide (the message says which and
/// asks for a suite table).
pub(super) fn default_recipe(
    target: &str,
    profile: RecipeProfile,
) -> Result<Option<SuiteTarget>, String> {
    let checkout = checkout_root();
    let embedded = faber_cli_core::package::embedded_runtime_root();
    let prebuilt_clif = faber_cli_core::package::has_embedded_clif_runtime();
    default_recipe_in_profile_with_clif(
        target,
        checkout.as_deref(),
        embedded.as_deref(),
        profile,
        prebuilt_clif,
    )
}

/// The build checkout this binary was compiled from, when its runtime tree is
/// still present. A worktree build names its own root; an installed or moved
/// binary falls back to the embedded cache in `default_recipe_in_profile`.
fn checkout_root() -> Option<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    if !root.join("runtime").is_dir() {
        return None;
    }
    Some(root.canonicalize().unwrap_or(root))
}

/// `default_recipe` against explicit roots in the default `Correctness` profile,
/// kept as a thin helper for tests exercising root resolution.
#[cfg(test)]
pub(super) fn default_recipe_in(
    target: &str,
    checkout: Option<&Path>,
    embedded: Option<&Path>,
) -> Result<Option<SuiteTarget>, String> {
    default_recipe_in_profile(target, checkout, embedded, RecipeProfile::Correctness)
}

/// `default_recipe` against explicit roots and build profile, without an
/// embedded `prebuilt-clif-runtime` archive, so tests can exercise checkout
/// resolution, embedded-runtime fallback, and release-flag overrides cleanly.
#[cfg(test)]
pub(super) fn default_recipe_in_profile(
    target: &str,
    checkout: Option<&Path>,
    embedded: Option<&Path>,
    profile: RecipeProfile,
) -> Result<Option<SuiteTarget>, String> {
    default_recipe_in_profile_with_clif(target, checkout, embedded, profile, false)
}

/// `default_recipe` against explicit roots, build profile, and prebuilt CLIF
/// archive availability.
pub(super) fn default_recipe_in_profile_with_clif(
    target: &str,
    checkout: Option<&Path>,
    embedded: Option<&Path>,
    profile: RecipeProfile,
    prebuilt_clif: bool,
) -> Result<Option<SuiteTarget>, String> {
    // The runtime base for a checkout-relative name: the checkout's own tree
    // when present, then the embedded cache when it carries the runtime. `None`
    // leaves the recipe without a runtime; the loader's existence checks then
    // name the missing directory.
    let base = |relative: &str| -> Option<PathBuf> {
        checkout
            .map(|root| root.join(relative))
            .or_else(|| embedded.map(|root| root.join(relative)))
    };
    let release = profile == RecipeProfile::Release;
    match target {
        #[cfg(feature = "corpus-rust")]
        "rust" => Ok(base("runtime/rust").map(|runtime| {
            let mut recipe = shell(Some(runtime));
            recipe.release = release;
            recipe
        })),
        #[cfg(not(feature = "corpus-rust"))]
        "rust" => Ok(Some(plugin_product_recipe("rust", "rs", release))),
        // The canonical lane is the legacy workspace Rust runner; it needs only
        // the runtime crate path (resolved by the loader).
        "canonical" => Ok(base("runtime/rust").map(|runtime| {
            let mut recipe = shell(Some(runtime));
            recipe.release = release;
            recipe
        })),
        "go" => Ok(Some(plugin_product_recipe("go", "go", false))),
        "ts" => {
            let mut recipe = shell(None).with_mode("external");
            recipe.emit = Some("ts".to_owned());
            recipe.extension = Some("ts".to_owned());
            recipe.product = true;
            recipe.emit_threads = true;
            recipe.runtime_tool = Some("node".to_owned());
            recipe.run = args(&["node", "{artifact}"]);
            recipe.package_run = args(&["node", "{artifact}"]);
            Ok(Some(recipe))
        }
        "swift" => Ok(Some(plugin_product_recipe("swift", "swift", release))),
        "c" => Ok(Some(plugin_product_recipe("c", "c", release))),
        "clif" => match checkout {
            Some(checkout) => Ok(Some(clif_recipe(
                checkout.join("runtime/clif"),
                &checkout.join("scripta/clif-link"),
            ))),
            None if prebuilt_clif => Ok(Some(plugin_product_recipe("clif", "o", release))),
            None => Err(format!(
                "standard target {target} needs an embedded clif runtime archive or the build checkout (scripta/clif-link and \
                 runtime/clif are not embedded); pin [targets.{target}] in corpus.toml"
            )),
        },
        "isa" => Ok(Some(plugin_product_recipe("isa", "o", release))),
        "python" => Ok(Some(python_recipe())),
        // Execute emitted `.wasm` binaries and `browser.mjs` package glue via
        // the checkout's Node host. Away from a checkout, keep the inline
        // `browser.mjs` fallback (with `--` so case flags never hit Node).
        "wasm" => {
            let mut recipe = shell(None).with_mode("external");
            recipe.emit = Some("wasm".to_owned());
            recipe.extension = Some("wasm".to_owned());
            recipe.product = true;
            recipe.runtime_tool = Some("node".to_owned());
            let run = match checkout {
                Some(checkout) => args(&[
                    "node",
                    &checkout
                        .join("emitters/wasm/runtime/host.mjs")
                        .display()
                        .to_string(),
                    "{artifact}",
                ]),
                None => args(&[
                    "node",
                    "--input-type=module",
                    "-e",
                    "import {basename} from 'node:path'; import {pathToFileURL} from 'node:url'; import {readFile} from 'node:fs/promises'; if (basename(process.argv[1]) !== 'browser.mjs') throw new Error('standalone wasm requires the build checkout (emitters/wasm/runtime/host.mjs)'); const m = await import(pathToFileURL(process.argv[1])); const x = m.instantiateFaber(await readFile(m.WASM_MODULE_URL), {seams: m.browserSeams(), onDiagnostic: text => process.stdout.write(text.endsWith('\\n') ? text : text + '\\n')}); (x.exports.incipit ?? x.exports.main)();",
                    "--",
                    "{artifact}",
                ]),
            };
            recipe.run = run.clone();
            recipe.package_run = run;
            Ok(Some(recipe))
        }
        "sexp" => Ok(Some(sexp_recipe())),
        "roundtrip" => Ok(Some(shell(None).with_mode("roundtrip"))),
        "mir" => Ok(Some(shell(None).with_mode("mir"))),
        _ => Ok(None),
    }
}

/// Return a named refusal when an external target runtime is not on PATH.
pub(super) fn require_runtime_tool(runtime_tool: &str) -> Result<(), String> {
    require_runtime_tool_in(runtime_tool, std::env::var_os("PATH").as_deref())
}

/// PATH-injected form used by the loader and its missing-tool regression test.
pub(super) fn require_runtime_tool_in(
    runtime_tool: &str,
    path: Option<&OsStr>,
) -> Result<(), String> {
    let found = path
        .into_iter()
        .flat_map(std::env::split_paths)
        .map(|directory| directory.join(runtime_tool))
        .any(|candidate| {
            if !candidate.is_file() {
                return false;
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                candidate
                    .metadata()
                    .is_ok_and(|metadata| metadata.permissions().mode() & 0o111 != 0)
            }
            #[cfg(not(unix))]
            {
                true
            }
        });
    if found {
        Ok(())
    } else {
        Err(format!(
            "{runtime_tool} runtime unavailable: required executable `{runtime_tool}` was not found on PATH"
        ))
    }
}

/// An empty recipe shell carrying only its runtime; per-target constructors
/// fill the rest.
fn shell(runtime: Option<PathBuf>) -> SuiteTarget {
    SuiteTarget {
        runtime,
        runtime_tool: None,
        mode: None,
        emit: None,
        extension: None,
        prepare: Vec::new(),
        build: Vec::new(),
        run: Vec::new(),
        package_run: Vec::new(),
        product: false,
        release: false,
        interpreter_requirement: None,
        files: BTreeMap::new(),
        links: BTreeMap::new(),
        stdout_lines: BTreeMap::new(),
        emit_threads: false,
    }
}

impl SuiteTarget {
    /// Set `mode` on a recipe shell (builder sugar for the mode-only lanes).
    fn with_mode(mut self, mode: &str) -> Self {
        self.mode = Some(mode.to_owned());
        self
    }
}

/// Template words as a recipe command.
fn args(parts: &[&str]) -> Vec<String> {
    parts.iter().map(|part| (*part).to_owned()).collect()
}

/// Product-build recipe for a native target whose `faber build -t <target>`
/// emits and links a runnable executable artifact directly (external emitter
/// plugins and prebuilt-runtime `clif`).
fn plugin_product_recipe(target: &str, extension: &str, release: bool) -> SuiteTarget {
    let mut recipe = shell(None).with_mode("external");
    recipe.emit = Some(target.to_owned());
    recipe.extension = Some(extension.to_owned());
    recipe.product = true;
    recipe.release = release;
    recipe.run = args(&["{artifact}"]);
    recipe
}

/// clif: prepare builds the runtime archive once (release, its own target
/// directory under the lane workspace), each case links against it with the
/// checkout's `scripta/clif-link` and runs the program.
fn clif_recipe(runtime: PathBuf, clif_link: &Path) -> SuiteTarget {
    let mut recipe = shell(Some(runtime));
    recipe.emit = Some("clif".to_owned());
    recipe.extension = Some("o".to_owned());
    recipe.prepare = args(&[
        "cargo",
        "build",
        "--release",
        "--locked",
        "--manifest-path",
        "{runtime}/Cargo.toml",
        "--target-dir",
        "{workspace}/clif-target",
    ]);
    recipe.build = args(&[
        &clif_link.display().to_string(),
        "{source}",
        "{workspace}/clif-target/release/libfaber_rt_clif.a",
        "{artifact}",
    ]);
    recipe.run = args(&["{artifact}"]);
    recipe
}

/// Python: the emitted source runs directly; no runtime or build step.
fn python_recipe() -> SuiteTarget {
    let mut recipe = shell(None);
    recipe.emit = Some("python".to_owned());
    recipe.extension = Some("py".to_owned());
    recipe.emit_threads = true;
    recipe.interpreter_requirement =
        faber_cli_core::package::target_recipe::interpreter_requirement("python");
    if let Some(requirement) = recipe.interpreter_requirement {
        recipe.run = args(&[requirement.program, "{source}"]);
        recipe.package_run = args(&[requirement.program, "{artifact}"]);
    }
    recipe
}

/// S-expression: compile without running (the build phase must not execute the
/// program, whose `main exit N` ends the process with N), then run it.
fn sexp_recipe() -> SuiteTarget {
    let mut recipe = shell(None);
    recipe.emit = Some("sexp".to_owned());
    recipe.extension = Some("rkt".to_owned());
    recipe.build = args(&[
        "racket",
        "-l",
        "racket/base",
        "-e",
        "(dynamic-require (list 'file \"{source}\") (void))",
    ]);
    recipe.run = args(&["racket", "{source}"]);
    recipe
}
