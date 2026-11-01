//! Merge backend TypeScript defaults with project command and compiler-option overrides.
//!
//! `backend_default` reads `runtime/typescript/recipe.toml` from a repository-shaped embedded
//! root. `with_project` applies an optional `[target.ts]` table: command vectors replace defaults
//! wholesale, while compiler-option keys replace individual JSON values without a deep merge.
//! Backend parsing rejects unknown schema keys and empty vectors. Project overrides and option
//! meanings are not validated here; command lookup later rejects empty or missing tools.
//!
//! Results are argument vectors, launcher substitution, and `tsconfig.json` text, never shell
//! scripts. File reads and tool-existence probes can return `PKG001` diagnostics with
//! `package_ts_recipe_invalid` or `package_ts_tool_missing`; no processes are launched here.
//! `ts_build` executes the merged recipe, while `ts_runtime` separately compiles runtime sources.

use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

use super::build_recipe::Toolchain;
use radix::module::diagnostics::Diagnostic;
use radix::program::manifest::ManifestTarget;
use serde::Deserialize;
use serde_json::{Map, Value};

/// The on-disk shape of `recipe.toml`. Unknown keys are denied so a typo in
/// the backend's own data fails the build instead of silently changing
/// nothing.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RecipeFile {
    /// Required literal build argv; parsing rejects an empty vector.
    build: Vec<String>,
    /// Required literal run argv; parsing rejects an empty vector.
    run: Vec<String>,
    /// Unchecked TypeScript option values; absent means no default options.
    #[serde(default)]
    compiler_options: Map<String, Value>,
}

/// The merged build recipe of one project: the backend defaults with the
/// project's `[target.ts]` changes applied. Build it with `backend_default` then `with_project`.
/// Fields remain mutable: callers must resolve each command before indexing or executing it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TsRecipe {
    /// Build command line, run in the project root; the first word is the
    /// tool, the rest its literal arguments. Empty overrides are retained until tool lookup.
    pub build: Vec<String>,
    /// Run command line; `{launcher}` names the generated `bin/<name>.js`. Empty means
    /// execution is unavailable; it is not a request to use the default command.
    pub run: Vec<String>,
    /// `compilerOptions` of the generated `tsconfig.json`, rendered verbatim
    /// by `tsconfig`. Keys and values are not checked against a TypeScript compiler version.
    pub compiler_options: Map<String, Value>,
}

/// A recipe failure as a package diagnostic carrying a stable issue fact,
/// so tests assert identity instead of prose.
fn recipe_error(message: impl Into<String>) -> Diagnostic {
    crate::package_diagnostic_error(message).with_arg("issue", "package_ts_recipe_invalid")
}

impl TsRecipe {
    /// The backend default recipe from a repository-shaped embedded runtime
    /// root, read from `<root>/runtime/typescript/recipe.toml`.
    ///
    /// # Errors
    ///
    /// A package diagnostic (`package_ts_recipe_invalid`) when the file
    /// cannot be read or does not parse as the recipe schema.
    pub(crate) fn backend_default(runtime_root: &Path) -> Result<Self, Diagnostic> {
        let path = super::ts_runtime::sources_dir(runtime_root).join("recipe.toml");
        let text = fs::read_to_string(&path).map_err(|err| {
            recipe_error(format!(
                "cannot read the TypeScript build recipe '{}': {err}",
                path.display()
            ))
        })?;
        Self::parse(&text).map_err(|message| recipe_error(format!("{}: {message}", path.display())))
    }

    /// Parse recipe text. Both command lines must name a command: a recipe
    /// that cannot run is refused here rather than at build time, when the
    /// project it was meant to build already half-exists. This checks vector length, not an
    /// executable name's contents, permissions, or availability.
    fn parse(text: &str) -> Result<Self, String> {
        let file: RecipeFile = toml::from_str(text).map_err(|err| err.to_string())?;
        if file.build.is_empty() || file.run.is_empty() {
            return Err("`build` and `run` must name a command".to_owned());
        }
        Ok(Self {
            build: file.build,
            run: file.run,
            compiler_options: file.compiler_options,
        })
    }

    /// Apply a project's `[target.ts]` changes: only the keys it states move.
    /// `None` (no manifest, or no `[target.ts]` table) returns the recipe
    /// unchanged. `build` and `run` replace their command line wholesale, and
    /// each `compiler_options` key replaces the same key, leaving the rest of
    /// the backend's options in place. Nested JSON objects replace, rather than merge with,
    /// their defaults. No validation or I/O occurs; even empty command overrides are accepted.
    pub(crate) fn with_project(mut self, project: Option<&ManifestTarget>) -> Self {
        let Some(project) = project else {
            return self;
        };
        if let Some(build) = &project.build {
            self.build.clone_from(build);
        }
        if let Some(run) = &project.run {
            self.run.clone_from(run);
        }
        for (key, value) in &project.compiler_options {
            self.compiler_options.insert(key.clone(), value.clone());
        }
        self
    }

    /// The project `tsconfig.json` text for this recipe: the merged options
    /// as `compilerOptions`, plus `include = ["src"]`, pretty-printed with a
    /// trailing newline so the file behaves like a hand-written one. Other top-level tsconfig
    /// keys cannot be overridden through this map. Serialization failure falls back to `{}`
    /// plus a newline rather than returning an error.
    pub(crate) fn tsconfig(&self) -> String {
        let mut config = Map::new();
        config.insert(
            "compilerOptions".to_owned(),
            Value::Object(self.compiler_options.clone()),
        );
        config.insert("include".to_owned(), Value::from(vec!["src"]));
        let mut text = serde_json::to_string_pretty(&Value::Object(config))
            .unwrap_or_else(|_| "{}".to_owned());
        text.push('\n');
        text
    }

    /// The run command line with `{launcher}` replaced by `launcher`'s
    /// display form in every word that contains it; other words pass through
    /// verbatim. Replacement is literal, including within word zero; paths use their display
    /// representation, with no quoting or shell splitting. An empty recipe yields an empty
    /// result, which tool lookup rejects.
    pub(crate) fn run_argv(&self, launcher: &Path) -> Vec<String> {
        let launcher = launcher.display().to_string();
        self.run
            .iter()
            .map(|part| part.replace("{launcher}", &launcher))
            .collect()
    }
}

/// The TypeScript toolchain label handed to the shared tool lookup, so a
/// missing `tsc` or `node` diagnostic names the product that needs it and
/// carries the issue `package_ts_tool_missing`.
const TS_TOOLCHAIN: Toolchain = Toolchain {
    programs: "TypeScript",
    issue: "package_ts_tool_missing",
};

// Tests probe for `tsc` directly instead of asserting on a diagnostic, so
// they reuse the shared lookup rather than a copy of it.
/// Test-only access to the shared file-existence lookup in `build_recipe`.
#[cfg(test)]
pub(crate) use super::build_recipe::find_tool;

/// Resolve a command's first word through the shared `build_recipe` lookup.
///
/// Reads process `PATH` and probes files; a name containing the platform's main separator is
/// checked directly instead. A match proves file existence, not executable permissions.
/// Remaining words are ignored, and no process is spawned.
///
/// # Errors
///
/// A package diagnostic (`package_ts_tool_missing`) when the command line is
/// empty or its first word resolves to no file. The latter diagnostic includes the tool name.
pub(crate) fn require_tool(argv: &[String]) -> Result<PathBuf, Diagnostic> {
    require_tool_on(argv, std::env::var_os("PATH").as_deref())
}

/// Resolve a command against an explicit search path without reading process `PATH`.
///
/// `None` disables search but still permits explicit tool paths. Uses the same file-only lookup
/// as `require_tool`, including its lack of executable-permission or extension checks.
///
/// # Errors
/// Returns `package_ts_tool_missing` for an empty vector or a first word resolving to no file.
pub(crate) fn require_tool_on(
    argv: &[String],
    path: Option<&OsStr>,
) -> Result<PathBuf, Diagnostic> {
    super::build_recipe::require_tool_on(argv, path, &TS_TOOLCHAIN).map_err(|diag| *diag)
}

#[cfg(test)]
#[path = "ts_recipe_test.rs"]
mod tests;
