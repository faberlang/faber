//! Driver-owned filesystem resolution for build-time `insere` expressions.
//!
//! Consumes parsed syntax with its matching interner and a source name used as a
//! filesystem anchor. Before semantic analysis, the driver collects authored
//! paths and supplies raw bytes or rejection reasons through `InsereFiles`.
//! Typechecking and `radix-semantic`'s embed-folding pass own position legality,
//! expected types, UTF-8 validation, literal construction, and SEM061 diagnostics.
//!
//! A usable anchor must name an existing file. Its parent is canonicalized; the
//! nearest ancestor containing `faber.toml` is the root, or that parent is used
//! for a loose file. Paths are root-relative, not relative to each nested source
//! directory. Lexical normalization rejects absolute paths and parent traversal
//! above the root; canonicalization checks symlink containment before reading.
//!
//! Resolution fails closed per authored spelling rather than aborting the walk.
//! Successful reads also produce canonical build-input paths, carried onward as
//! `AnalyzedModule::embedded_inputs`. Discovery and reads are filesystem effects;
//! no file is written and no process is launched. Reads are neither deduplicated
//! nor an atomic filesystem snapshot; containment is checked before opening.
//! The source anchor is checked, not reread: the AST may come from an editor's
//! supplied text while the existing file establishes its directory. Collection
//! follows the shared `radix-syntax` visitor's selected children, not every field
//! in the AST; omissions are described at `authored_insere_paths`.

use std::path::{Component, Path, PathBuf};

use crate::semantic::embed::{InsereFiles, InsereRejection, InsereSource};
use radix_lexer::Interner;
use radix_syntax::{Expr, ExprKind, Program, Visitor, walk_expr};

/// Presence of this file selects a root; its contents are not parsed here.
const MANIFEST_FILE: &str = "faber.toml";

/// Answers for semantic folding together with dependencies of successful reads.
///
/// A rejected path contributes a table entry but not an input path. Empty fields
/// mean no embeds were collected; empty `inputs` alone may also mean all failed.
pub(crate) struct ResolvedInsere {
    /// Bytes or rejection keyed by exact authored spelling; repeats replace earlier answers.
    pub files: InsereFiles,
    /// Canonical paths in successful-read traversal order, including duplicates.
    pub inputs: Vec<PathBuf>,
}

/// Collect and resolve embeds visited in `program` before semantic analysis.
///
/// `interner` must own the AST's path symbols. `source_name` must name an existing
/// file for root discovery; it need not contain the same bytes as the supplied
/// AST. With no collected paths, returns empty data without probing the source.
/// Otherwise, an unavailable root records `NoSourceRoot` for every collected path.
/// Path and read failures remain per-path answers, not immediate diagnostics.
///
/// Repeated spellings are read repeatedly and the last answer wins in `files`;
/// each successful read still appends to `inputs`. Different spellings of the
/// same canonical file remain distinct table keys and are also read separately.
/// The collector does not decide whether an embed is in a legal or executable
/// position, so even an occurrence rejected later can cause a read now.
///
/// # Panics
///
/// Panics if a visited path symbol indexes beyond `interner`'s string table.
/// A mismatched interner with an in-range handle can instead resolve the wrong path.
pub(crate) fn resolve_insere_files(program: &Program, interner: &Interner, source_name: &str) -> ResolvedInsere {
    let mut resolved = ResolvedInsere { files: InsereFiles::new(), inputs: Vec::new() };
    let paths = authored_insere_paths(program, interner);
    if paths.is_empty() {
        return resolved;
    }
    let root = embed_root(Path::new(source_name));
    for path in paths {
        let source = match &root {
            Some(root) => read_embed(root, &path, &mut resolved.inputs),
            None => InsereSource::Rejected(InsereRejection::NoSourceRoot),
        };
        resolved.files.insert(path, source);
    }
    resolved
}

/// Collect exact path spellings in syntax traversal order, retaining duplicates.
///
/// The syntax visitor bounds recursion. A depth-pruned subtree is not collected;
/// any later semantic lookup without an answer fails closed as `NoSourceRoot`.
/// Its walkers omit bare object field names and string keys; computed keys,
/// spreads, and nested test suites are traversed subject to the depth limit.
/// Coverage of all legal embed positions is not verified;
/// consult `radix-syntax`'s statement/expression walkers when extending a site.
/// This is syntactic collection, not control-flow reachability or position checking.
fn authored_insere_paths(program: &Program, interner: &Interner) -> Vec<String> {
    let mut collector = InserePaths { interner, paths: Vec::new() };
    collector.visit_program(program);
    collector.paths
}

/// Syntax-only collector; path symbols must belong to the borrowed interner.
struct InserePaths<'a> {
    /// Owns the path symbols; resolution does not decode or normalize the spelling.
    interner: &'a Interner,
    /// Collected occurrences, not unique paths or canonical file identities.
    paths: Vec<String>,
}

impl Visitor for InserePaths<'_> {
    /// Observe embed expressions reached by the shared visitor, then keep its child traversal.
    fn visit_expr(&mut self, expr: &Expr) {
        if let ExprKind::Embed(insere) = &expr.kind {
            self.paths
                .push(self.interner.resolve(insere.path).to_owned());
        }
        // Continuing through supported children is necessary to reach embeds in
        // function defaults and compile-time bodies, not just outer initializers.
        walk_expr(self, expr);
    }
}

/// Find a canonical parent-based root for an existing source-file anchor.
///
/// Returns `None` if the anchor is not a file or its parent cannot be
/// canonicalized, including ordinary stdin/in-memory labels. Manifest presence
/// alone selects an ancestor; malformed manifest contents do not affect this
/// lookup. A relative filename with an empty parent uses the current directory.
/// Only the parent is canonicalized: a symlink used as the source filename
/// anchors discovery at the link's directory, not at the target file's parent.
fn embed_root(source: &Path) -> Option<PathBuf> {
    if !source.is_file() {
        return None;
    }
    let dir = source.parent().unwrap_or_else(|| Path::new("."));
    let dir = if dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        dir
    };
    let dir = dir.canonicalize().ok()?;
    let root = dir
        .ancestors()
        .find(|candidate| candidate.join(MANIFEST_FILE).is_file())
        .map_or_else(|| dir.clone(), Path::to_path_buf);
    Some(root)
}

/// Resolve and read one authored spelling beneath an already canonical `root`.
///
/// Lexical policy runs before filesystem lookup; canonical containment runs
/// before reading. `NotFound` during canonicalization is `Missing`; other
/// canonicalization failures and all read errors are `Unreadable`. An outside
/// canonical target is `EscapesPackage`. Only a complete successful read appends
/// its canonical path to `inputs`; empty bytes are a valid success. No text decoding
/// or file-size limit is applied here.
///
/// The check and read are separate filesystem operations, so concurrent symlink
/// or directory replacement can invalidate the containment observation. This is
/// not a race-free sandbox against an adversarially changing filesystem.
fn read_embed(root: &Path, authored: &str, inputs: &mut Vec<PathBuf>) -> InsereSource {
    let relative = match package_relative(authored) {
        Ok(relative) => relative,
        Err(rejection) => return InsereSource::Rejected(rejection),
    };
    let canonical = match root.join(relative).canonicalize() {
        Ok(canonical) => canonical,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return InsereSource::Rejected(InsereRejection::Missing);
        }
        Err(_) => return InsereSource::Rejected(InsereRejection::Unreadable),
    };
    // Lexical normalization cannot detect a symlink leading outside the root.
    // Compare path components of the resolved target, not textual prefixes.
    if !canonical.starts_with(root) {
        return InsereSource::Rejected(InsereRejection::EscapesPackage);
    }
    match std::fs::read(&canonical) {
        Ok(bytes) => {
            inputs.push(canonical);
            InsereSource::Bytes(bytes)
        }
        Err(_) => InsereSource::Rejected(InsereRejection::Unreadable),
    }
}

/// Normalize a root-relative spelling without accessing the filesystem.
///
/// Uses host path-component rules, with an additional leading slash/backslash
/// rejection. `.` is ignored; `..` cancels an accumulated normal component but
/// cannot climb above the root. An absolute/rooted/prefixed path is
/// `AbsolutePath`, upward escape is `EscapesPackage`, and a normalized empty
/// path is `Missing`. A nonempty result still requires physical containment
/// and read checks; normalization does not establish that a file exists.
fn package_relative(authored: &str) -> Result<PathBuf, InsereRejection> {
    let path = Path::new(authored);
    if authored.starts_with(['/', '\\']) || path.has_root() || path.is_absolute() {
        return Err(InsereRejection::AbsolutePath);
    }
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Normal(part) => normalized.push(part),
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() {
                    return Err(InsereRejection::EscapesPackage);
                }
            }
            Component::RootDir | Component::Prefix(_) => return Err(InsereRejection::AbsolutePath),
        }
    }
    if normalized.as_os_str().is_empty() {
        return Err(InsereRejection::Missing);
    }
    Ok(normalized)
}

#[cfg(test)]
#[path = "insere_test.rs"]
mod tests;

#[cfg(test)]
#[path = "insere_position_test.rs"]
mod position_tests;
