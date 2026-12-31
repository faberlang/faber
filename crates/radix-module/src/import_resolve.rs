//! Filesystem import lookup for module-level path compilation.
//!
//! `crate::program` supplies a driver session, importing file, authored specifier, and optional
//! template map. Namespace lookup accepts relative, `norma:`, generic provider, and `§` template
//! forms and returns an existing `.fab` path or `ImportResolveError`. Bare package spellings
//! have a separate source-root helper. These functions locate files; they neither read target
//! source nor parse/analyze it, and do not construct import interfaces or a package graph.
//!
//! Relative targets are canonicalized for package containment, including symlinks, but returned
//! paths keep their lookup spelling. Template suffixes receive a lexical traversal check; template
//! values and provider module paths are joined without that canonical containment check. Do not
//! treat every successful namespace result as a security boundary or canonical identity.
//!
//! Lookup probes files/directories and reads manifests. Package-root walks are cached in the
//! session, including misses. Provider-name scans cache each home/segment result process-wide;
//! configured and Norma-fallback homes are shared process state, with a test-only thread override
//! for the configured home.
//! Keep filesystem layout and cache-affecting policy stable while those caches are in use.
//! I/O/manifest failures generally become misses or structured resolution errors rather than
//! emitted diagnostics; no files are written and no processes are launched. `crate::program`
//! loads the selected source and supplies explicit import contracts to `crate::driver`.

use handroll::FxHashMap;
use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use crate::driver::Session;

/// Process-wide configured library home paired with whether it is the managed store (`~/.faber/libraries`):
/// explicit CLI `--library-home` / `[paths].library_home` sets `managed = false`, while
/// [`set_managed_library_home`] sets `managed = true`.
///
/// A usable test-only thread-local override is checked before this setting.
/// Missing override directories fall through to the process-wide policy.
static CONFIGURED_LIBRARY_HOME: Mutex<Option<(PathBuf, bool)>> = Mutex::new(None);

/// Process-wide Norma-only secondary home, searched after the configured home and before in-tree.
static NORMA_FALLBACK_LIBRARY_HOME: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Replace the process-wide explicit library-home setting used by provider lookup.
///
/// `None` clears the override, permitting the in-tree fallback. This stores the path as supplied:
/// existence is checked by lookup, not by this setter. Existing sessions and provider-name cache
/// entries are not invalidated. A poisoned setting mutex silently leaves the previous value in
/// place; there is no diagnostic or I/O here. Product code supplies the CLI/config policy.
pub fn set_configured_library_home(home: Option<PathBuf>) {
    if let Ok(mut setting) = CONFIGURED_LIBRARY_HOME.lock() {
        *setting = home.map(|path| (path, false));
    }
}

/// Replace the process-wide library-home setting with the managed store (`~/.faber/libraries`).
///
/// Unlike [`set_configured_library_home`], managed homes resolve only scoped `@<owner>/<pkg>`
/// imports (plus package `[dependencies]` aliases) and refuse unscoped non-`norma` providers.
pub fn set_managed_library_home(home: Option<PathBuf>) {
    if let Ok(mut setting) = CONFIGURED_LIBRARY_HOME.lock() {
        *setting = home.map(|path| (path, true));
    }
}

/// Clone the stored process-wide override without checking existence or applying fallbacks.
///
/// `None` means no setting or a poisoned setting mutex. This does not observe the test-only
/// thread override; use `library_home` for the first currently usable search home.
#[must_use]
pub fn configured_library_home_setting() -> Option<PathBuf> {
    CONFIGURED_LIBRARY_HOME
        .lock()
        .ok()
        .and_then(|setting| setting.as_ref().map(|(path, _)| path.clone()))
}

/// Whether the stored process-wide library-home setting is the managed library store.
#[must_use]
pub fn configured_library_home_is_managed() -> bool {
    CONFIGURED_LIBRARY_HOME
        .lock()
        .ok()
        .and_then(|setting| setting.as_ref().map(|(_, managed)| *managed))
        .unwrap_or(false)
}

/// Replace the process-wide secondary home used only for `norma:*` imports.
///
/// Lookup probes `<home>/norma` directly; it does not scan manifests in this home. A poisoned
/// setting mutex silently leaves the previous value in place, matching the configured-home seam.
pub fn set_norma_fallback_library_home(home: Option<PathBuf>) {
    if let Ok(mut setting) = NORMA_FALLBACK_LIBRARY_HOME.lock() {
        *setting = home;
    }
}

/// Clone the stored Norma-only secondary home without checking its contents.
#[must_use]
pub fn norma_fallback_library_home_setting() -> Option<PathBuf> {
    NORMA_FALLBACK_LIBRARY_HOME
        .lock()
        .ok()
        .and_then(|setting| setting.clone())
}

/// Process-wide memo: library home → provider segment → provider repo dir.
///
/// A miss of `<home>/<provider>` scans sibling manifests for `[library].provider` and records
/// the result for that home/segment pair. `None` caches a miss, including failed reads; each new
/// segment can cause another scan. Direct-directory hits bypass the memo. Keys retain the
/// supplied home spelling, not a canonicalized filesystem identity. Keep installed layouts
/// stable for the process lifetime; changing the configured home does not clear old entries.
type ProviderNameMap = FxHashMap<PathBuf, FxHashMap<String, Option<PathBuf>>>;

/// Lazily initialized shared cache; poisoned access becomes a lookup miss.
static PROVIDER_NAME_MEMO: OnceLock<Mutex<ProviderNameMap>> = OnceLock::new();

/// Initialize only the cache container; filesystem scans happen at lookup misses.
fn provider_name_memo() -> &'static Mutex<ProviderNameMap> {
    PROVIDER_NAME_MEMO.get_or_init(|| Mutex::new(FxHashMap::default()))
}

/// Clear the provider-name memo (tests only).
#[cfg(test)]
pub(crate) fn clear_provider_name_memo() {
    if let Ok(mut memo) = provider_name_memo().lock() {
        memo.clear();
    }
}

/// Parse a nonempty `[paths].source` string without validating it as a relative directory.
/// Malformed TOML, absent rows, wrong types, and empty strings all return `None`.
#[must_use]
fn paths_source_from_manifest(toml_source: &str) -> Option<String> {
    toml::from_str::<toml::Value>(toml_source)
        .ok()?
        .get("paths")?
        .get("source")?
        .as_str()
        .filter(|source| !source.is_empty())
        .map(str::to_owned)
}

/// Thread-local home override supplied by test support.
#[cfg(any(test, feature = "test-support"))]
pub(crate) use crate::test_support::library_home_test_support;

/// Structured import lookup refusal; no diagnostic has been emitted.
///
/// Callers attach source context and route by `issue`, not by parsing the display text.
/// Filesystem and manifest errors are usually collapsed into the relevant lookup failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportResolveError {
    /// Human-readable explanation of why resolution failed.
    pub message: String,
    /// Stable issue identifier for diagnostic routing.
    pub issue: &'static str,
}

impl fmt::Display for ImportResolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({})", self.message, self.issue)
    }
}

/// Locate an existing source file for a namespace import without reading its source.
///
/// `from_file` anchors relative paths, package-root discovery, and owning-library self-imports;
/// it need not itself be read. `templates == None` disables `§name/rest` resolution. Template
/// values are joined to the nearest ancestor containing `faber.toml`. For provider imports
/// (`<provider>:<module>`), if `from_file` lives inside a package whose manifest declares
/// `[library] provider = "<provider>"`, that package's own source root is authoritative and does
/// not fall back to another home. Otherwise provider roots come from the configured home.
/// `norma:*` also searches its dedicated fallback and then in-tree Norma. The
/// first located provider shadows later homes even if its requested module is missing. Relative
/// forms must start with `.`; bare source-root forms are handled separately by the program layer.
///
/// File probing tries an explicit `.fab` file, replacement extension `.fab`, then `mod.fab`.
/// Returned paths are not canonicalized. Only the relative branch applies canonical package
/// containment; provider/template results have the narrower checks described in this module.
/// The session memoizes package roots, while provider-name scans use a shared cache.
///
/// # Errors
///
/// Returns `ImportResolveError` for unknown forms, missing templates/providers/files or a
/// relative target outside its canonical package root. Failure to canonicalize that root or
/// target is also a containment error. No target source is loaded and no diagnostics are emitted.
///
/// # Panics
///
/// Can panic if the session's package-root memo is already borrowed incompatibly through its
/// interior-mutable cell. Ordinary missing paths use the error result instead.
pub fn resolve_namespace_import(
    session: &Session,
    from_file: &Path,
    import_path: &str,
    templates: Option<&BTreeMap<String, String>>,
) -> Result<PathBuf, ImportResolveError> {
    // Template lookup precedes all provider parsing because its payload has a separate base.
    if let Some(rest) = import_path.strip_prefix('§') {
        return resolve_template_import(session, from_file, rest, templates).ok_or_else(|| ImportResolveError {
            message: format!("template import '§{rest}' could not be resolved"),
            issue: "import_resolve_template_not_found",
        });
    }

    if matches!(import_path, "norma:math" | "faber:math") {
        return Err(ImportResolveError {
            message: "norma:math has been retired; use built-in float methods such as x.sin() and the π literal"
                .to_owned(),
            issue: "import_resolve_norma_math_retired",
        });
    }

    if let Some(module_path) = import_path
        .strip_prefix("norma:")
        .or_else(|| import_path.strip_prefix("faber:"))
    {
        match resolve_self_provider_import(session, from_file, "norma", module_path) {
            SelfProviderLookup::Resolved(path) => return Ok(path),
            SelfProviderLookup::MissingModule => {
                return Err(ImportResolveError {
                    message: format!("stdlib import '{import_path}' not found in owning library package"),
                    issue: "import_resolve_norma_not_found",
                });
            }
            SelfProviderLookup::NotOwner => {}
        }
        if let Some(path) = resolve_library_provider_import(session, "norma", module_path) {
            return Ok(path);
        }
        return Err(ImportResolveError {
            message: format!("stdlib import '{import_path}' not found"),
            issue: "import_resolve_norma_not_found",
        });
    }

    if let Some((provider, module_path)) = import_path.split_once(':')
        && !provider.is_empty()
        && !module_path.is_empty()
        && !module_path.contains(':')
        && (is_valid_provider_segment(provider) || parse_scoped_provider(provider).is_some())
    {
        // Rewrite package-local `[dependencies]` alias (`alias = "@owner/pkg[@ver]"`) before
        // library lookup so `mycode:utils` resolves identically to `@owner/pkg:utils`.
        let aliased = resolve_dependency_alias(session, from_file, provider);
        let effective_provider = aliased.as_deref().unwrap_or(provider);

        if let Some((owner, pkg)) = parse_scoped_provider(effective_provider) {
            if let Some(path) =
                resolve_scoped_library_provider_import(session, owner, pkg, effective_provider, module_path)
            {
                return Ok(path);
            }
            let home = session
                .config
                .library_home
                .clone()
                .or_else(library_home)
                .map_or_else(|| "unset".to_owned(), |h| h.display().to_string());
            return Err(ImportResolveError {
                message: format!(
                    "provider import '{import_path}' could not be resolved for `{effective_provider}` (library home: {home}; install with `faber library install {effective_provider}`)"
                ),
                issue: "import_resolve_provider_not_found",
            });
        }

        match resolve_self_provider_import(session, from_file, effective_provider, module_path) {
            SelfProviderLookup::Resolved(path) => return Ok(path),
            SelfProviderLookup::MissingModule => {
                return Err(ImportResolveError {
                    message: format!(
                        "provider import '{import_path}' not found in owning library package '{effective_provider}'"
                    ),
                    issue: "import_resolve_provider_not_found",
                });
            }
            SelfProviderLookup::NotOwner => {}
        }
        if session.config.library_home_managed
            || (session.config.library_home.is_none() && configured_home_is_managed_for_lookup())
        {
            return Err(ImportResolveError {
                message: format!(
                    "unscoped library import '{import_path}' cannot resolve from the managed library store; use `import from \"@<owner>/{provider}:{module_path}\"` or map `{provider} = \"@<owner>/{provider}\"` under `[dependencies]` in faber.toml"
                ),
                issue: "import_resolve_unscoped_managed_provider",
            });
        }
        if let Some(path) = resolve_library_provider_import(session, effective_provider, module_path) {
            return Ok(path);
        }
        let home = session
            .config
            .library_home
            .clone()
            .or_else(library_home)
            .map_or_else(|| "unset".to_owned(), |h| h.display().to_string());
        return Err(ImportResolveError {
            message: format!("provider import '{import_path}' could not be resolved (library home: {home})"),
            issue: "import_resolve_provider_not_found",
        });
    }

    if !import_path.starts_with('.') {
        return Err(ImportResolveError {
            message: format!("import path '{import_path}' is not a recognized import form"),
            issue: "import_resolve_unknown_form",
        });
    }

    let base = session
        .config
        .import_base_override
        .as_ref()
        .filter(|(staged, _)| staged == from_file)
        .map(|(_, anchor)| anchor.as_path())
        .or_else(|| from_file.parent());
    let Some(base) = base else {
        return Err(ImportResolveError {
            message: format!("no parent directory for '{}'", from_file.display()),
            issue: "import_resolve_no_parent",
        });
    };
    let candidate = base.join(import_path);
    let Some(target) = resolve_fab_file_with_overlay(&session.config, &candidate) else {
        return Err(ImportResolveError {
            message: format!("relative import '{import_path}' not found from '{}'", from_file.display()),
            issue: "import_resolve_file_not_found",
        });
    };
    contain_relative_import(session, from_file, import_path, target)
}

/// Contain a resolved relative import under the resolving package's canonical
/// root.
///
/// Containment is decided on the canonicalized target, never on the spelling:
/// an in-package `../` import resolves, while a `..` escape or a symlink
/// pointing outside the root is rejected before the target is read.
/// Manifestless loose files use their own directory as the root, mirroring
/// package discovery for direct-file input; a file with no directory has no
/// boundary to enforce.
fn contain_relative_import(
    session: &Session,
    from_file: &Path,
    import_path: &str,
    target: PathBuf,
) -> Result<PathBuf, ImportResolveError> {
    // Bundled sources have no filesystem root to canonicalize. Their overlay
    // is authoritative only within the reserved virtual Norma root.
    let virtual_root = Path::new(crate::driver::EMBEDDED_NORMA_ROOT);
    if from_file.starts_with(virtual_root) {
        let normalized = crate::driver::lexical_normalize_overlay_path(&target);
        if normalized.starts_with(virtual_root) && session.config.overlay_source_for(&normalized).is_some() {
            return Ok(normalized);
        }
        return Err(ImportResolveError {
            message: format!("relative import '{import_path}' resolves outside bundled Norma"),
            issue: "import_resolve_escape",
        });
    }
    let root = session
        .config
        .import_base_override
        .as_ref()
        .filter(|(staged, _)| staged == from_file)
        .map(|(_, anchor)| anchor.clone())
        .or_else(|| {
            find_package_root_with_session(session, from_file).or_else(|| {
                from_file.parent().map(|parent| {
                    if parent.as_os_str().is_empty() {
                        PathBuf::from(".")
                    } else {
                        parent.to_path_buf()
                    }
                })
            })
        });
    let Some(root) = root else {
        return Ok(target);
    };
    let escape_error = |reason: String| ImportResolveError {
        message: format!("relative import '{import_path}' {reason}"),
        issue: "import_resolve_escape",
    };
    let canonical_root = root
        .canonicalize()
        .map_err(|error| escape_error(format!("package root {} cannot be resolved: {error}", root.display())))?;
    let canonical_target = match target.canonicalize() {
        Ok(canonical) => canonical,
        Err(error) => {
            if session.config.overlay_source_for(&target).is_some()
                && let (Some(parent), Some(file_name)) = (target.parent(), target.file_name())
                && let Ok(canonical_parent) = parent.canonicalize()
            {
                canonical_parent.join(file_name)
            } else {
                return Err(escape_error(format!("target cannot be resolved: {error}")));
            }
        }
    };
    if !canonical_target.starts_with(&canonical_root) {
        return Err(escape_error(format!(
            "resolves outside the package root: {}",
            canonical_target.display()
        )));
    }
    Ok(target)
}

/// Resolve a template suffix using the nearest package manifest and caller-supplied values.
///
/// Both name and remainder must be nonempty. Only the remainder receives the slash-based
/// traversal check; template values are trusted joins and symlinks are not contained here.
/// `None` covers disabled templates, malformed suffixes, unknown names, missing roots/files,
/// and filesystem misses. The outer resolver assigns their common diagnostic issue.
fn resolve_template_import(
    session: &Session,
    from_file: &Path,
    spec: &str,
    templates: Option<&BTreeMap<String, String>>,
) -> Option<PathBuf> {
    let templates = templates?;

    let slash_pos = spec.find('/')?;
    let name = &spec[..slash_pos];
    let rest = &spec[slash_pos + 1..];

    if name.is_empty() || rest.is_empty() {
        return None;
    }

    // The appended suffix must not override the template base with an absolute or parent path.
    if contains_path_traversal(rest) {
        return None;
    }

    let template_value = templates.get(name)?;
    let package_root = find_package_root_with_session(session, from_file)?;

    let candidate = package_root.join(template_value).join(rest);
    resolve_fab_file_with_overlay(&session.config, &candidate)
}

/// Reject a slash-based absolute path or any slash-delimited parent (`..`) component.
///
/// Used for template suffixes and source-root imports. Even `a/../b` is rejected without
/// attempting normalization; an empty string or `.` is not rejected. This is a lexical filter,
/// not filesystem containment: it does not inspect symlinks, backslashes, or platform drive
/// prefixes. Callers needing a directory boundary must separately canonicalize and contain it.
#[must_use]
pub fn contains_path_traversal(path: &str) -> bool {
    path.starts_with('/') || path == ".." || path.starts_with("../") || path.contains("/../") || path.ends_with("/..")
}

/// Resolve a package-form import (`math`, `lib/util` — bare source-root
/// spelling) against the importing file's package source root.
///
/// The CLI-path mirror of the package machinery's source-root form: the
/// candidate is resolved from the discovered package root's `[paths].source`
/// (`src` by default, `.` for package-root sources; other source roots are
/// not part of the supported set and fail closed). Returns the source root
/// used and the resolved target file, so callers can re-derive the same
/// resolution through the relative-import spelling. `None` covers traversal rejection, no
/// manifest, failed manifest reads, unsupported roots, and missing targets. This helper alone
/// does not check symlink containment; the caller re-derives the relative import to apply it.
pub(crate) fn resolve_source_root_import(
    session: &Session,
    from_file: &Path,
    import_path: &str,
) -> Option<(PathBuf, PathBuf)> {
    if contains_path_traversal(import_path) {
        return None;
    }
    let package_root = find_package_root_with_session(session, from_file)?;
    let manifest = std::fs::read_to_string(package_root.join("faber.toml")).ok()?;
    let base = match paths_source_from_manifest(&manifest).as_deref() {
        None | Some("src") => package_root.join("src"),
        Some(".") => package_root.clone(),
        Some(_) => return None,
    };
    let resolved = resolve_fab_file_with_overlay(&session.config, &base.join(import_path))?;
    Some((base, resolved))
}

/// Whether two file paths discover the same nearest package root in this session.
///
/// Relative paths are first joined to the current directory when available, but symlinks and
/// parent components are not canonicalized. Root equality is therefore path equality, not a
/// filesystem-identity proof. Missing roots return `false`, including when both are missing.
/// This is program/discovery policy; module analysis consumes caller-supplied namespace seams
/// instead of discovering imports itself.
#[must_use]
pub(crate) fn same_package(session: &Session, from_file: &Path, target_file: &Path) -> bool {
    let from = absolute_path(from_file);
    let target = absolute_path(target_file);
    match (
        find_package_root_with_session(session, &from),
        find_package_root_with_session(session, &target),
    ) {
        (Some(from_root), Some(target_root)) => from_root == target_root,
        _ => false,
    }
}

/// Anchor a relative spelling to the current directory, retaining it if that query fails.
/// No canonicalization or existence check is performed.
fn absolute_path(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().map_or_else(|_| path.to_path_buf(), |cwd| cwd.join(path))
    }
}

/// Find the nearest ancestor directory whose `faber.toml` is a file.
///
/// Starts at `from_file.parent()` and probes upward without reading or validating manifest
/// contents. `None` means no parent or no visible manifest; metadata failures are misses.
/// The returned path keeps the input's relative/absolute spelling and is not canonicalized.
/// This uncached form suits discovery without a driver session; compile-path callers can use
/// `find_package_root_with_session` to avoid repeated probes.
#[must_use]
pub fn find_package_root(from_file: &Path) -> Option<PathBuf> {
    if from_file.starts_with(crate::driver::EMBEDDED_NORMA_ROOT) {
        return None;
    }
    let start = from_file.parent()?.to_path_buf();
    walk_up_to_manifest(&start)
}

/// Find the nearest package root with the lookup policy of `find_package_root` and session caching.
///
/// Every visited directory caches the discovered root or `None`, including on failed walks.
/// Keys retain path spellings; callers wanting equivalent relative/absolute paths to share an
/// entry must normalize them first. A hit avoids filesystem probes but is not revalidated after
/// manifest/layout changes. The cache is shared by session re-wraps and dies with the run.
///
/// # Panics
///
/// Panics if the session's package-root cell already has an incompatible active borrow.
#[must_use]
pub fn find_package_root_with_session(session: &Session, from_file: &Path) -> Option<PathBuf> {
    if from_file.starts_with(crate::driver::EMBEDDED_NORMA_ROOT) {
        return None;
    }
    let start = from_file.parent()?.to_path_buf();
    let mut cache = session.memos.package_roots.borrow_mut();
    if let Some(hit) = cache.get(&start) {
        return hit.clone();
    }

    let mut walked = Vec::new();
    let mut candidate = start;
    let result = loop {
        if let Some(hit) = cache.get(&candidate) {
            break hit.clone();
        }
        walked.push(candidate.clone());
        if candidate.join("faber.toml").is_file() {
            break Some(candidate);
        }
        if !candidate.pop() {
            break None;
        }
    };
    for dir in walked {
        cache.insert(dir, result.clone());
    }
    result
}

/// One ancestor walk to the nearest `faber.toml`, shared by both
/// [`find_package_root`] entry forms.
fn walk_up_to_manifest(start: &Path) -> Option<PathBuf> {
    let mut candidate = start.to_path_buf();
    loop {
        if candidate.join("faber.toml").is_file() {
            return Some(candidate);
        }
        if !candidate.pop() {
            return None;
        }
    }
}

/// Accept only nonempty ASCII alphanumeric, underscore, and hyphen provider names.
/// This checks the provider segment, not the module path after the colon.
fn is_valid_provider_segment(provider: &str) -> bool {
    !provider.is_empty()
        && provider
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

/// Accept nonempty ASCII alphanumeric, `_`, `-`, `.` segments without `.` or `..` traversal.
fn is_valid_scoped_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment != "."
        && segment != ".."
        && !segment.contains("..")
        && segment
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

/// Parse `@<owner>/<pkg>` into `(owner, pkg)` when both segments are valid.
fn parse_scoped_provider(provider: &str) -> Option<(&str, &str)> {
    let rest = provider.strip_prefix('@')?;
    let (owner, pkg) = rest.split_once('/')?;
    if pkg.contains('/') {
        return None;
    }
    (is_valid_scoped_segment(owner) && is_valid_scoped_segment(pkg)).then_some((owner, pkg))
}

/// Look up an unscoped `[dependencies]` alias (`alias = "@owner/pkg[@ver]"`) in `from_file`'s
/// nearest `faber.toml`, returning the canonical `@<owner>/<pkg>` provider when present.
fn resolve_dependency_alias(session: &Session, from_file: &Path, provider: &str) -> Option<String> {
    if provider == "norma" || provider.starts_with('@') || is_synthetic_input_path(from_file) {
        return None;
    }
    let from = absolute_path(from_file);
    let package_root = find_package_root_with_session(session, &from)?;
    let manifest = std::fs::read_to_string(package_root.join("faber.toml")).ok()?;
    let value: toml::Value = toml::from_str(&manifest).ok()?;
    let raw = value.get("dependencies")?.get(provider)?.as_str()?;
    let rest = raw.strip_prefix('@')?;
    let provider_part = match rest.split_once('@') {
        Some((path, ver)) if !ver.is_empty() && !ver.contains('@') => path,
        Some(_) => return None,
        None => rest,
    };
    let canonical = format!("@{provider_part}");
    parse_scoped_provider(&canonical)
        .is_some()
        .then_some(canonical)
}

/// Whether the active configured home (ignoring any test-only thread override) is managed.
fn configured_home_is_managed_for_lookup() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        if library_home_test_support::get_thread_library_home().is_some() {
            return false;
        }
    }
    configured_library_home_is_managed()
}

/// Probe a scoped `@<owner>/<pkg>` library against explicit or managed library homes.
fn resolve_scoped_library_provider_import(
    session: &Session,
    owner: &str,
    pkg: &str,
    canonical: &str,
    module_path: &str,
) -> Option<PathBuf> {
    if let Some(home) = session
        .config
        .library_home
        .as_deref()
        .filter(|home| home.is_dir())
    {
        let found = if session.config.library_home_managed {
            find_scoped_repo_managed(home, owner, pkg)
        } else {
            find_scoped_repo_explicit(home, owner, pkg, canonical)
        };
        return found.and_then(|repo| resolve_provider_module(&repo, module_path));
    }
    if let Some(configured) = configured_library_home() {
        let managed = configured_home_is_managed_for_lookup();
        let found = if managed {
            find_scoped_repo_managed(&configured, owner, pkg)
        } else {
            find_scoped_repo_explicit(&configured, owner, pkg, canonical)
        };
        if let Some(repo) = found {
            return resolve_provider_module(&repo, module_path);
        }
        if managed {
            return None;
        }
    }
    None
}

/// Managed store probe: strictly `<home>/@<owner>/<pkg>`.
fn find_scoped_repo_managed(home: &Path, owner: &str, pkg: &str) -> Option<PathBuf> {
    let scoped = home.join(format!("@{owner}")).join(pkg);
    scoped.is_dir().then_some(scoped)
}

/// Explicit library-home probe: `<home>/@<owner>/<pkg>`, `<home>/<owner>/<pkg>`, then `<home>/<pkg>`
/// when `<home>/<pkg>/faber.toml` exists and matches `<pkg>` or `@<owner>/<pkg>`.
fn find_scoped_repo_explicit(home: &Path, owner: &str, pkg: &str, canonical: &str) -> Option<PathBuf> {
    let at_scoped = home.join(format!("@{owner}")).join(pkg);
    if at_scoped.is_dir() {
        return Some(at_scoped);
    }
    let owner_scoped = home.join(owner).join(pkg);
    if owner_scoped.is_dir() {
        return Some(owner_scoped);
    }
    let flat = home.join(pkg);
    if flat.is_dir() && flat_checkout_matches_scoped(&flat, pkg, canonical) {
        return Some(flat);
    }
    None
}

/// Verify `<home>/<pkg>/faber.toml` exists and declares `package.name` or `library.provider`
/// matching `<pkg>` or `@<owner>/<pkg>`.
fn flat_checkout_matches_scoped(repo: &Path, pkg: &str, canonical: &str) -> bool {
    let Ok(toml_source) = std::fs::read_to_string(repo.join("faber.toml")) else {
        return false;
    };
    let Ok(value) = toml::from_str::<toml::Value>(&toml_source) else {
        return false;
    };
    let package_name = value
        .get("package")
        .and_then(|p| p.get("name"))
        .and_then(toml::Value::as_str);
    let provider_name = value
        .get("library")
        .and_then(|l| l.get("provider"))
        .and_then(toml::Value::as_str);
    package_name == Some(pkg) || provider_name == Some(pkg) || provider_name == Some(canonical)
}

/// Select the first home containing a provider, then probe only that provider's source root.
/// A broken source root or missing module shadows later homes rather than trying another copy.
fn resolve_library_provider_import(session: &Session, provider: &str, module_path: &str) -> Option<PathBuf> {
    let session_home = session
        .config
        .library_home
        .as_deref()
        .filter(|home| home.is_dir());
    if provider == "norma" {
        if let Some(home) = session_home
            && let Some(provider_repo) = provider_repo_for_segment(home, provider)
        {
            return resolve_provider_module(&provider_repo, module_path);
        }
        if let Some(configured) = configured_library_home()
            && let Some(provider_repo) = provider_repo_for_segment(&configured, provider)
        {
            return resolve_provider_module(&provider_repo, module_path);
        }
        if let Some(fallback) = session.config.norma_fallback_home.as_deref() {
            let provider_repo = fallback.join("norma");
            if provider_repo.is_dir() {
                return resolve_provider_module(&provider_repo, module_path);
            }
        }
        if let Some(fallback) = norma_fallback_library_home_setting() {
            let provider_repo = fallback.join("norma");
            if provider_repo.is_dir() {
                return resolve_provider_module(&provider_repo, module_path);
            }
        }
        let embedded = Path::new(crate::driver::EMBEDDED_NORMA_ROOT).join(module_path);
        if is_safe_provider_module_path(module_path)
            && let Some(path) = resolve_fab_file_with_overlay(&session.config, &embedded)
        {
            return Some(path);
        }
        return in_tree_library_home()
            .map(|home| home.join("norma"))
            .filter(|repo| repo.is_dir())
            .and_then(|repo| resolve_provider_module(&repo, module_path));
    }

    if let Some(home) = session_home
        && let Some(provider_repo) = provider_repo_for_segment(home, provider)
    {
        return resolve_provider_module(&provider_repo, module_path);
    }
    let provider_repo = configured_library_home().and_then(|home| provider_repo_for_segment(&home, provider))?;
    resolve_provider_module(&provider_repo, module_path)
}

/// Outcome of probing whether `from_file`'s own containing package owns a provider segment.
enum SelfProviderLookup {
    /// `from_file` belongs to a package declaring `[library] provider = "<provider>"`, and
    /// `<module_path>` resolved inside that package's source root.
    Resolved(PathBuf),
    /// `from_file` belongs to the package owning `provider`, but `<module_path>` does not exist
    /// inside its source root; callers must not fall back to another checkout in a library home.
    MissingModule,
    /// `from_file` is not inside a package declaring `[library] provider = "<provider>"`.
    NotOwner,
}

/// Whether `path` is a synthetic/in-memory diagnostic label (such as `<stdin>`) or an
/// unanchored nonexistent relative name that must not inherit the current working directory's
/// package context.
fn is_synthetic_input_path(path: &Path) -> bool {
    let has_synthetic_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.starts_with('<') && name.ends_with('>'));
    if has_synthetic_name {
        return true;
    }
    !path.is_absolute() && !path.is_file()
}

/// Resolve `<provider>:<module_path>` directly against the importing file's own library package
/// when that package's `faber.toml` declares `[library] provider = "<provider>"`.
///
/// Mirrors the package loader's self-provider lock entry so single-file routes (`faber format`,
/// `faber check --air`, etc.) resolve a library's sibling `<provider>:*` imports without needing
/// `--library-home` or a checkout directory name matching the provider segment. Reads exclusively
/// from `[library] provider` (never `[package] provider`) to match `ManifestLibrary` and
/// `ManifestPackage`'s `#[serde(deny_unknown_fields)]`, which `faber check` and `faber test`
/// enforce. Synthetic input paths (such as `<stdin>`) are excluded so stdin never infers an
/// owning package from the current working directory.
fn resolve_self_provider_import(
    session: &Session,
    from_file: &Path,
    provider: &str,
    module_path: &str,
) -> SelfProviderLookup {
    if is_synthetic_input_path(from_file) {
        return SelfProviderLookup::NotOwner;
    }
    let from = absolute_path(from_file);
    let Some(package_root) = find_package_root_with_session(session, &from) else {
        return SelfProviderLookup::NotOwner;
    };
    let Ok(manifest) = std::fs::read_to_string(package_root.join("faber.toml")) else {
        return SelfProviderLookup::NotOwner;
    };
    if provider_name_from_manifest(&manifest).as_deref() != Some(provider) {
        return SelfProviderLookup::NotOwner;
    }
    match resolve_provider_module(&package_root, module_path) {
        Some(path) => SelfProviderLookup::Resolved(path),
        None => SelfProviderLookup::MissingModule,
    }
}

/// Validate a provider module path before joining it onto a source root.
///
/// Rejects empty strings, backslashes (Windows path separators and traversal), colons (drive
/// prefixes or extra separators), leading/trailing/empty `/` segments, `.` or `..` segments, and
/// any platform path component other than `Component::Normal`.
fn is_safe_provider_module_path(module_path: &str) -> bool {
    if module_path.is_empty()
        || module_path.contains('\\')
        || module_path.contains(':')
        || contains_path_traversal(module_path)
    {
        return false;
    }
    if !module_path
        .split('/')
        .all(|segment| !segment.is_empty() && segment != "." && segment != "..")
    {
        return false;
    }
    let mut components = Path::new(module_path).components();
    components.next().is_some()
        && Path::new(module_path)
            .components()
            .all(|component| matches!(component, std::path::Component::Normal(_)))
}

/// Probe a selected provider checkout; a missing module does not search a later checkout.
fn resolve_provider_module(provider_repo: &Path, module_path: &str) -> Option<PathBuf> {
    if !is_safe_provider_module_path(module_path) {
        return None;
    }
    let source_root = installed_provider_source_root(provider_repo)?;
    resolve_fab_file(&source_root.join(module_path))
}

/// Locate the provider repo directory for an import segment.
///
/// Directory-name convention first (`<home>/<segment>`). When the convention
/// misses, fall back to a manifest scan: a sibling package whose `faber.toml`
/// declares `[library] provider = "<segment>"`, regardless of its directory name.
/// The scan result is memoized per (home, segment).
fn provider_repo_for_segment(home: &Path, provider: &str) -> Option<PathBuf> {
    let direct = home.join(provider);
    if direct.is_dir() {
        return Some(direct);
    }
    let Ok(mut memo) = provider_name_memo().lock() else {
        return None;
    };
    let by_segment = memo.entry(home.to_path_buf()).or_default();
    if let Some(cached) = by_segment.get(provider) {
        return cached.clone();
    }
    let found = scan_home_for_provider(home, provider);
    by_segment.insert(provider.to_owned(), found.clone());
    found
}

/// Read immediate child manifests until one declares this `[library].provider`.
/// Unreadable/nonpackage entries are skipped; directory iteration order chooses among duplicate
/// declarations and is unspecified. A failed home listing is a miss, not an emitted diagnostic.
fn scan_home_for_provider(home: &Path, provider: &str) -> Option<PathBuf> {
    for entry in std::fs::read_dir(home).ok()?.flatten() {
        let dir = entry.path();
        if !dir.is_dir() {
            continue;
        }
        let manifest_path = dir.join("faber.toml");
        let Ok(manifest) = std::fs::read_to_string(&manifest_path) else {
            continue;
        };
        if provider_name_from_manifest(&manifest).as_deref() == Some(provider) {
            return Some(dir);
        }
    }
    None
}

/// Parse the `[library] provider` value from a `faber.toml` manifest source.
///
/// The declared provider segment is the namespace other packages import, independent of the
/// checkout's directory name. Returns `None` for malformed TOML, missing rows, nonstring values,
/// or empty strings. Whitespace and segment validity are not normalized here.
#[must_use]
fn provider_name_from_manifest(toml_source: &str) -> Option<String> {
    toml::from_str::<toml::Value>(toml_source)
        .ok()?
        .get("library")?
        .get("provider")?
        .as_str()
        .filter(|provider| !provider.is_empty())
        .map(str::to_owned)
}

/// Probe `<build-time crate directory>/../../native` as the in-tree Norma fallback.
///
/// Returns the noncanonical path only when it is currently a directory; `None` also covers
/// metadata failure. This uses the compiler's build-time manifest directory, not the caller's
/// working directory or installed executable location. No manifest or library contents are read.
#[must_use]
pub fn in_tree_library_home() -> Option<PathBuf> {
    let home = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native");
    home.is_dir().then_some(home)
}

/// Return the first configured override that currently names a directory.
/// Tests prefer their thread-local override, then try the process-wide setting. Nonexistent
/// paths and metadata/lock failures are ignored; in-tree fallback is added by `library_homes`.
fn configured_library_home() -> Option<PathBuf> {
    // Thread-local override (test-only): keeps parallel vertex-source tests
    // from picking up a transient temp path.
    #[cfg(any(test, feature = "test-support"))]
    {
        if let Some(ref home) = library_home_test_support::get_thread_library_home()
            && home.is_dir()
        {
            return Some(home.clone());
        }
    }
    // Process-wide setting (CLI `--library-home` / `[paths].library_home`).
    configured_library_home_setting().filter(|home| home.is_dir())
}

/// Build the ordered display homes: usable configured override, then in-tree Norma fallback.
/// Identical path spellings are deduplicated, but equivalent symlink spellings are not.
/// Empty means neither home is visible; no provider manifests are read by this helper.
fn library_homes() -> Vec<PathBuf> {
    let mut homes = Vec::new();
    if let Some(configured) = configured_library_home() {
        homes.push(configured);
    }
    if let Some(in_tree) = in_tree_library_home()
        && !homes.contains(&in_tree)
    {
        homes.push(in_tree);
    }
    homes
}

/// Return the first currently usable library home, or `None` if neither search home exists.
///
/// Prefers a configured directory, then the build-time in-tree Norma fallback. This is a display
/// choice, not proof that any provider or module exists there. Paths are not canonicalized.
#[must_use]
pub fn library_home() -> Option<PathBuf> {
    library_homes().into_iter().next()
}

/// Use a nonempty manifest source root, else `src`, else the provider directory itself.
/// A declared source root must exist and prevents fallback if missing. An unreadable/malformed
/// manifest behaves like no declaration; declared paths are joined without containment checks.
fn installed_provider_source_root(provider_repo: &Path) -> Option<PathBuf> {
    let manifest_path = provider_repo.join("faber.toml");
    if manifest_path.is_file()
        && let Ok(toml_str) = std::fs::read_to_string(&manifest_path)
    {
        let config = paths_source_from_manifest(&toml_str);
        if let Some(source_rel) = &config {
            let root = provider_repo.join(source_rel);
            return root.is_dir().then_some(root);
        }
    }
    // Missing, unreadable, or unusable manifest data keeps legacy source-layout defaults.
    let fallback = provider_repo.join("src");
    if fallback.is_dir() {
        Some(fallback)
    } else if provider_repo.is_dir() {
        Some(provider_repo.to_path_buf())
    } else {
        None
    }
}

/// Probe explicit `.fab`, replacement extension `.fab`, then a directory's `mod.fab`.
/// Probes follow symlinks and collapse metadata errors into misses; no source contents are read.
/// Extension replacement is intentional (`a.other` probes `a.fab`, not `a.other.fab`).
fn resolve_fab_file(path: &Path) -> Option<PathBuf> {
    if path.extension().and_then(|ext| ext.to_str()) == Some("fab") && path.is_file() {
        return Some(path.to_path_buf());
    }

    let with_extension = path.with_extension("fab");
    if with_extension.is_file() {
        return Some(with_extension);
    }

    let init_file = path.join("mod.fab");
    if init_file.is_file() {
        return Some(init_file);
    }

    None
}

/// Probe explicit `.fab`, replacement extension `.fab`, then `mod.fab`,
/// consulting `config.source_overlay` before filesystem metadata so unsaved
/// IDE buffers resolve as importable modules.
fn resolve_fab_file_with_overlay(config: &crate::driver::Config, path: &Path) -> Option<PathBuf> {
    let exists = |candidate: &Path| config.overlay_source_for(candidate).is_some() || candidate.is_file();

    if path.extension().and_then(|ext| ext.to_str()) == Some("fab") && exists(path) {
        return Some(path.to_path_buf());
    }

    let with_extension = path.with_extension("fab");
    if exists(&with_extension) {
        return Some(with_extension);
    }

    let init_file = path.join("mod.fab");
    if exists(&init_file) {
        return Some(init_file);
    }

    None
}

#[cfg(test)]
#[path = "import_resolve_test.rs"]
mod tests;
