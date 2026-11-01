//! TypeScript build recipe: data owned by the backend, changed by the project.
//!
//! The backend ships its default recipe as `recipe.toml` beside its runtime
//! sources, inside the embedded runtime (a repository-shaped root; see
//! `super::embedded_runtime`). A project's `faber.toml` `[target.ts]` states
//! only its changes: `build` and `run` replace a command line, and each
//! `compiler_options` key replaces the same key of the recipe. `faber` runs
//! the merged recipe without knowing the target. Tools come from `PATH`; a
//! missing one fails by name.
//!
//! Everything here reads and merges data; no command is spawned by this
//! module. The only input is the backend `recipe.toml`, and failures are
//! package diagnostics (`PKG001`) carrying the issue `package_ts_recipe_invalid`
//! (a bad recipe file) or `package_ts_tool_missing` (the shared tool lookup).
//! Executing the merged commands belongs to `super::ts_build`; compiling the
//! runtime they build against belongs to `super::ts_runtime`.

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
    build: Vec<String>,
    run: Vec<String>,
    #[serde(default)]
    compiler_options: Map<String, Value>,
}

/// The merged build recipe of one project: the backend defaults with the
/// project's `[target.ts]` changes applied. Build it with
/// [`Self::backend_default`] then [`Self::with_project`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TsRecipe {
    /// Build command line, run in the project root; the first word is the
    /// tool, the rest its arguments.
    pub build: Vec<String>,
    /// Run command line; `{launcher}` names the generated `bin/<name>.js`.
    pub run: Vec<String>,
    /// `compilerOptions` of the generated `tsconfig.json`, rendered verbatim
    /// by [`Self::tsconfig`].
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
    /// project it was meant to build already half-exists.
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
    /// the backend's options in place.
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
    /// trailing newline so the file behaves like a hand-written one.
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
    /// verbatim. The result is a full command line: word zero is the tool.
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
#[cfg(test)]
pub(crate) use super::build_recipe::find_tool;

/// Resolve the program of a command line from `PATH`, or fail naming it.
///
/// # Errors
///
/// A package diagnostic (`package_ts_tool_missing`) when the command line is
/// empty or its first word is no file on `PATH`.
pub(crate) fn require_tool(argv: &[String]) -> Result<PathBuf, Diagnostic> {
    require_tool_on(argv, std::env::var_os("PATH").as_deref())
}

/// [`require_tool`] against an explicit `PATH` value, so callers and tests
/// can exercise the lookup without borrowing the ambient environment. Same
/// failure surface as [`require_tool`].
pub(crate) fn require_tool_on(
    argv: &[String],
    path: Option<&OsStr>,
) -> Result<PathBuf, Diagnostic> {
    super::build_recipe::require_tool_on(argv, path, &TS_TOOLCHAIN).map_err(|diag| *diag)
}

#[cfg(test)]
#[path = "ts_recipe_test.rs"]
mod tests;
