//! Static Norma-leaf screening of executable package source.
//!
//! An executable role (emitter or lifter) runs on the user's machine, so its source is scanned
//! before anything is compiled or activated. Every `norma:<leaf>` reference in a `.fab` file is
//! collected lexically; the scan is deliberately over-approximate (a mention inside a string
//! counts), because it refuses rather than permits. Only the `stdio` and `fs` leaves are allowed
//! by default; every other leaf must be named explicitly by the installer.

use std::collections::BTreeSet;
use std::path::Path;

/// Leaves every executable package may use without explicit approval.
pub const DEFAULT_ALLOWED: [&str; 2] = ["stdio", "fs"];

const MAX_ENTRIES: usize = 20_000;
const MAX_DEPTH: usize = 64;
const MAX_FILE_BYTES: u64 = 8 * 1024 * 1024;

/// Norma module leaves referenced by one source text, sorted.
pub fn declared_leaves(source: &str) -> BTreeSet<String> {
    let bytes = source.as_bytes();
    let mut leaves = BTreeSet::new();
    let mut index = 0;
    while let Some(position) = source[index..].find("norma:") {
        let start = index + position + "norma:".len();
        let mut end = start;
        while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
            end += 1;
        }
        if end > start {
            leaves.insert(source[start..end].to_owned());
        }
        index = end.max(start);
    }
    leaves
}

/// Validate an `--allow-leaves` spelling: a comma-separated list of leaf names, or nothing.
///
/// # Errors
/// Returns an error for malformed names.
pub fn parse_allow(input: &str) -> Result<Vec<String>, String> {
    if input.trim().is_empty() {
        return Ok(Vec::new());
    }
    let mut names = Vec::new();
    for name in input.split(',').map(str::trim) {
        if name.is_empty()
            || !name
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
        {
            return Err(format!("invalid leaf name `{name}`"));
        }
        names.push(name.to_owned());
    }
    Ok(names)
}

fn walk(
    root: &Path,
    relative: &Path,
    leaves: &mut BTreeSet<String>,
    entries: &mut usize,
    depth: usize,
) -> Result<(), String> {
    if depth > MAX_DEPTH {
        return Err("package directory nesting exceeds limit".into());
    }
    let mut children = Vec::new();
    for entry in std::fs::read_dir(root.join(relative)).map_err(|e| e.to_string())? {
        *entries += 1;
        if *entries > MAX_ENTRIES {
            return Err("package entry count exceeds limit".into());
        }
        children.push(entry.map_err(|e| e.to_string())?);
    }
    children.sort_by_key(|e| e.file_name());
    for entry in children {
        let path = relative.join(entry.file_name());
        let kind = entry.file_type().map_err(|e| e.to_string())?;
        if kind.is_dir() {
            walk(root, &path, leaves, entries, depth + 1)?;
        } else if kind.is_file()
            && entry
                .file_name()
                .to_str()
                .is_some_and(|n| n.ends_with(".fab"))
        {
            let full = root.join(&path);
            let len = std::fs::metadata(&full).map_err(|e| e.to_string())?.len();
            if len > MAX_FILE_BYTES {
                return Err(format!("{} exceeds size limit", path.display()));
            }
            let text = std::fs::read_to_string(&full)
                .map_err(|_| format!("{} is not UTF-8 source", path.display()))?;
            leaves.extend(declared_leaves(&text));
        }
    }
    Ok(())
}

/// Collect every Norma leaf the package source references and refuse unapproved ones.
///
/// # Errors
/// Returns an error naming the refused leaves, or when the tree cannot be read.
pub fn screen(root: &Path, allow: &[String]) -> Result<Vec<String>, String> {
    for name in allow {
        if name.is_empty()
            || !name
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
        {
            return Err(format!("invalid leaf name `{name}`"));
        }
    }
    let mut leaves = BTreeSet::new();
    walk(root, Path::new(""), &mut leaves, &mut 0, 0)?;
    let refused: Vec<_> = leaves
        .iter()
        .filter(|leaf| !DEFAULT_ALLOWED.contains(&leaf.as_str()) && !allow.contains(leaf))
        .cloned()
        .collect();
    if !refused.is_empty() {
        return Err(format!(
            "package uses Norma leaves {} that are not approved; rerun with --allow-leaves {}",
            refused.join(", "),
            refused.join(",")
        ));
    }
    Ok(leaves.into_iter().collect())
}
