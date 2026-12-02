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
//! simulation suites carry no recipe tables of their own). `clif` additionally needs
//! `scripta/clif-link` and `runtime/clif`, which are not embedded: away from a
//! checkout the `clif` default is refused with that reason, and a suite must
//! pin its own table.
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
    "sexp",
    "c",
    "swift",
    "roundtrip",
    "mir",
];

/// Whether `target` is a standard target the harness can serve by default.
pub(super) fn has_default(target: &str) -> bool {
    STANDARD_TARGETS.contains(&target)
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
    let embedded = faber_cli::package::embedded_runtime_root();
    default_recipe_in_profile(target, checkout.as_deref(), embedded.as_deref(), profile)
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

/// `default_recipe` against explicit roots and build profile, so tests can
/// exercise both the embedded fallback and release-flag overrides without the
/// real checkout.
pub(super) fn default_recipe_in_profile(
    target: &str,
    checkout: Option<&Path>,
    embedded: Option<&Path>,
    profile: RecipeProfile,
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
        // The Rust lanes need only the runtime crate; the loader resolves and
        // checks it (an embedded_only suite replaces it with the embedded one).
        "rust" | "canonical" => Ok(base("runtime/rust").map(|runtime| {
            let mut recipe = shell(Some(runtime));
            recipe.release = release;
            recipe
        })),
        "go" => Ok(base("runtime/go").map(go_recipe)),
        "ts" => Ok(base("runtime/typescript").map(ts_recipe)),
        "swift" => Ok(base("runtime/swift").map(|runtime| swift_recipe(runtime, release))),
        "c" => Ok(base("runtime/c").map(|runtime| c_recipe(runtime, release))),
        "clif" => match checkout {
            Some(checkout) => Ok(Some(clif_recipe(
                checkout.join("runtime/clif"),
                &checkout.join("scripta/clif-link"),
            ))),
            None => Err(format!(
                "standard target {target} needs the build checkout (scripta/clif-link and \
                 runtime/clif are not embedded); pin [targets.{target}] in corpus.toml"
            )),
        },
        "python" => Ok(Some(python_recipe())),
        "wasm" => match base("runtime/wasm") {
            Some(runtime) => Ok(Some(wasm_recipe(runtime))),
            None => Err(
                "standard target wasm needs the wasm host runtime (runtime/wasm/host.mjs is not \
                 embedded); pin [targets.wasm] in corpus.toml"
                    .to_owned(),
            ),
        },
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

/// Go: emit, compile with the module replace pointing at the runtime, run.
fn go_recipe(runtime: PathBuf) -> SuiteTarget {
    let mut recipe = shell(Some(runtime));
    recipe.emit = Some("go".to_owned());
    recipe.extension = Some("go".to_owned());
    recipe.emit_threads = true;
    recipe.build = args(&["go", "build", "-buildvcs=false", "-o", "{artifact}", "."]);
    recipe.run = args(&["{artifact}"]);
    recipe.files.insert(
        PathBuf::from("go.mod"),
        "module fabercorpus\n\ngo 1.22\n\nrequire faber/rt v0.0.0\nreplace faber/rt => {runtime}\n"
            .to_owned(),
    );
    recipe
}

/// TypeScript: compile with `tsc`, run on node with the runtime linked into
/// `node_modules`; a linked package artifact runs through `package_run`.
fn ts_recipe(runtime: PathBuf) -> SuiteTarget {
    let mut recipe = shell(Some(runtime));
    recipe.emit = Some("ts".to_owned());
    recipe.extension = Some("ts".to_owned());
    recipe.emit_threads = true;
    // The runtime package is ESM (`type: module`) and its leaf modules read
    // `import.meta`; CommonJS rejects both. `nodenext` keeps a case directory
    // without a package file on the CommonJS output the run command loads,
    // while the runtime keeps its ESM semantics. The runtime's relative
    // imports carry `.ts` extensions for Node, so tsc needs both the import
    // extension flag and the rewrite that emits a loadable specifier.
    recipe.build = args(&[
        "tsc",
        "--target",
        "ES2022",
        "--module",
        "nodenext",
        "--moduleResolution",
        "nodenext",
        "--strict",
        "--skipLibCheck",
        "--allowImportingTsExtensions",
        "--rewriteRelativeImportExtensions",
        "{source}",
    ]);
    recipe.run = args(&["node", "{case_dir}/main.js"]);
    recipe.package_run = args(&["node", "{artifact}"]);
    recipe.links.insert(
        PathBuf::from("node_modules/@faber/runtime"),
        "{runtime}".to_owned(),
    );
    recipe
}

/// Swift: prepare compiles the runtime module once per lane, each case builds
/// against it and runs the linked program. Release mode adds `-O` to both steps.
fn swift_recipe(runtime: PathBuf, release: bool) -> SuiteTarget {
    let mut recipe = shell(Some(runtime));
    recipe.emit = Some("swift".to_owned());
    recipe.extension = Some("swift".to_owned());
    recipe.emit_threads = true;
    recipe.release = release;
    recipe.prepare = if release {
        args(&[
            "swiftc",
            "-O",
            "-parse-as-library",
            "-module-name",
            "FaberRuntime",
            "-emit-module",
            "-emit-module-path",
            "{workspace}/FaberRuntime.swiftmodule",
            "-static",
            "-emit-library",
            "-o",
            "{workspace}/libFaberRuntime.a",
            "{runtime}/Sources/FaberRuntime/*.swift",
        ])
    } else {
        args(&[
            "swiftc",
            "-parse-as-library",
            "-module-name",
            "FaberRuntime",
            "-emit-module",
            "-emit-module-path",
            "{workspace}/FaberRuntime.swiftmodule",
            "-static",
            "-emit-library",
            "-o",
            "{workspace}/libFaberRuntime.a",
            "{runtime}/Sources/FaberRuntime/*.swift",
        ])
    };
    recipe.build = if release {
        args(&[
            "swiftc",
            "-O",
            "{source}",
            "-o",
            "{artifact}",
            "-I",
            "{workspace}",
            "-L",
            "{workspace}",
            "-lFaberRuntime",
        ])
    } else {
        args(&[
            "swiftc",
            "{source}",
            "-o",
            "{artifact}",
            "-I",
            "{workspace}",
            "-L",
            "{workspace}",
            "-lFaberRuntime",
        ])
    };
    recipe.run = args(&["{artifact}"]);
    recipe
}

/// C: strict C11 with UBSan/ASan in correctness mode (leak detection off, since
/// the arena never frees by design), or `-O2` without sanitizers in release mode.
fn c_recipe(runtime: PathBuf, release: bool) -> SuiteTarget {
    let mut recipe = shell(Some(runtime));
    recipe.emit = Some("c".to_owned());
    recipe.extension = Some("c".to_owned());
    recipe.emit_threads = true;
    recipe.release = release;
    if release {
        recipe.build = args(&[
            "cc",
            "-std=c11",
            "-O2",
            "-pthread",
            "-I",
            "{runtime}",
            "-o",
            "{artifact}",
            "{source}",
            "-lm",
        ]);
        recipe.run = args(&["{artifact}"]);
    } else {
        recipe.build = args(&[
            "cc",
            "-std=c11",
            "-pedantic",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unused-variable",
            "-pthread",
            "-fsanitize=undefined,address",
            "-fno-sanitize-recover=all",
            "-I",
            "{runtime}",
            "-o",
            "{artifact}",
            "{source}",
            "-lm",
        ]);
        recipe.run = args(&["env", "ASAN_OPTIONS=detect_leaks=0", "{artifact}"]);
    }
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
        faber_cli::package::target_recipe::interpreter_requirement("python");
    if let Some(requirement) = recipe.interpreter_requirement {
        recipe.run = args(&[requirement.program, "{source}"]);
    }
    recipe
}

/// WebAssembly: assemble WAT and invoke the exported Faber entry through the
/// repository's Node wasm host.
fn wasm_recipe(runtime: PathBuf) -> SuiteTarget {
    let mut recipe = shell(Some(runtime));
    recipe.runtime_tool = Some("node".to_owned());
    recipe.emit = Some("wasm-text".to_owned());
    recipe.extension = Some("wat".to_owned());
    recipe.build = args(&["wat2wasm", "{source}", "-o", "{artifact}"]);
    // `wasmtime run` cannot define the closed `faber_rt_v1` import surface, so
    // the run goes through the repository's Node host (`runtime/wasm/host.mjs`),
    // which interns the module's declared literal table and implements the v1
    // rows the corpus cases import.
    recipe.run = args(&["node", "{runtime}/host.mjs", "{artifact}"]);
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
