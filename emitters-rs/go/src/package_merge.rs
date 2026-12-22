//! Fold a package's sibling Go module files into the entry source.
//!
//! `faber build --target go` writes one file per flattened unit; the
//! single-stream emit path (`faber emit -t go` and the `faber corpus
//! --target go` recipe that captures stdout into `main.go`) can carry only
//! one. Every sibling is the same `package main`, so merging is a preamble
//! fold: union the import specs, keep the entry header and body, append each
//! sibling body. A source that is not that shape fails with a named
//! [`PackageMergeError`] rather than being folded into garbage.

use std::collections::BTreeSet;
use std::fmt;

/// A Go source that does not have the generated `package main` shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackageMergeError {
    /// `entry` or the sibling file name that could not be split.
    pub unit: String,
}

impl fmt::Display for PackageMergeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Go package merge expected a `package main` source for `{}`",
            self.unit
        )
    }
}

impl std::error::Error for PackageMergeError {}

/// Preamble split of one generated Go source.
struct GoFileParts<'a> {
    /// Source through the `package main` clause (leading comments included).
    header: &'a str,
    /// Import specs in source order (`"fmt"`, `str "strings"`).
    imports: Vec<String>,
    /// Source after the import section.
    body: &'a str,
}

/// Split a generated Go file into header, imports, and body.
///
/// Returns `None` for source without a `package main` clause: the caller
/// reports it rather than folding an unexpected shape.
fn split_go_file(code: &str) -> Option<GoFileParts<'_>> {
    let mut header_end = None;
    let mut body_start = None;
    let mut imports = Vec::new();
    let mut in_import_block = false;
    let mut cursor = 0usize;

    for line in code.split_inclusive('\n') {
        let line_start = cursor;
        cursor += line.len();
        let trimmed = line.trim();

        if in_import_block {
            if trimmed == ")" {
                in_import_block = false;
            } else if let Some(spec) = import_spec(trimmed) {
                imports.push(spec);
            }
            continue;
        }

        if header_end.is_none() {
            if trimmed.is_empty() || trimmed.starts_with("//") {
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("package ")
                && rest.trim() == "main"
            {
                header_end = Some(cursor);
            }
            continue;
        }

        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "import (" {
            in_import_block = true;
            continue;
        }
        if let Some(spec) = trimmed.strip_prefix("import ")
            && let Some(spec) = import_spec(spec)
        {
            imports.push(spec);
            continue;
        }
        body_start = Some(line_start);
        break;
    }

    let header_end = header_end?;
    Some(GoFileParts {
        header: &code[..header_end],
        imports,
        body: &code[body_start.unwrap_or(cursor)..],
    })
}

/// Extract the import spec from a quoted import line or block member.
fn import_spec(spec: &str) -> Option<String> {
    let spec = spec.trim().trim_end_matches(';').trim();
    if spec.is_empty() || spec.starts_with("//") {
        return None;
    }
    let quote = spec.find('"')?;
    spec[quote + 1..].find('"')?;
    Some(spec.to_owned())
}

/// Merge `modules` into `entry_code` as one Go source.
///
/// The entry file keeps its header (generated comment, build constraints) and
/// body; each sibling module contributes its import specs and body, in input
/// order. Import specs are unioned by their full text, so a package imported
/// by several units appears once while the same path under two different
/// aliases keeps both. With no modules the entry source is returned byte for
/// byte.
///
/// # Errors
///
/// Returns [`PackageMergeError`] naming the first source (entry or sibling)
/// that has no `package main` clause.
pub fn merge_package_modules(
    entry_code: &str,
    modules: &[(String, String)],
) -> Result<String, PackageMergeError> {
    if modules.is_empty() {
        return Ok(entry_code.to_owned());
    }
    let entry = split_go_file(entry_code).ok_or_else(|| PackageMergeError {
        unit: "entry".to_owned(),
    })?;

    let mut imports: BTreeSet<String> = entry.imports.iter().cloned().collect();
    let mut bodies: Vec<&str> = Vec::new();
    for (name, code) in modules {
        let module = split_go_file(code).ok_or_else(|| PackageMergeError { unit: name.clone() })?;
        imports.extend(module.imports);
        let body = module.body.trim_matches('\n');
        if !body.is_empty() {
            bodies.push(body);
        }
    }

    let mut out = String::with_capacity(entry_code.len());
    out.push_str(entry.header);
    if !out.ends_with('\n') {
        out.push('\n');
    }
    let mut specs = imports.into_iter();
    if let Some(first) = specs.next() {
        let rest: Vec<String> = specs.collect();
        out.push('\n');
        if rest.is_empty() {
            out.push_str("import ");
            out.push_str(&first);
            out.push('\n');
        } else {
            out.push_str("import (\n");
            out.push('\t');
            out.push_str(&first);
            out.push('\n');
            for spec in &rest {
                out.push('\t');
                out.push_str(spec);
                out.push('\n');
            }
            out.push_str(")\n");
        }
    }
    let entry_body = entry.body.trim_matches('\n');
    if !entry_body.is_empty() {
        out.push('\n');
        out.push_str(entry_body);
        out.push('\n');
    }
    for body in bodies {
        out.push('\n');
        out.push_str(body);
        out.push('\n');
    }
    Ok(out)
}

#[cfg(test)]
#[path = "package_merge_test.rs"]
mod tests;
