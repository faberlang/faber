//! Structural isolation invariants between `crates/*` and `emitters/*`.
//!
//! Enforces three one-way dependency boundaries so external GPU/target emitters
//! stay decoupled from private compiler internals and from one another:
//!
//! 1. **Zero `crates/*` -> `emitters/*` dependencies** across `[dependencies]`,
//!    `[dev-dependencies]`, `[build-dependencies]`, and all `[target.*.dependencies]`,
//!    `[target.*.dev-dependencies]`, and `[target.*.build-dependencies]` sections
//!    (including subtable and dotted-key forms), checked by both resolved `path`
//!    and package name.
//! 2. **Public-only `emitters/*` production dependencies**: every production
//!    (`[dependencies]`, `[build-dependencies]`, and their `[target.*]` variants)
//!    workspace edge of every non-`hw-tests` crate under `emitters/<emitter>/`
//!    must stay within the same `emitters/<emitter>/` subtree or target a crate
//!    under `crates/` exported to public `faberlang/faber` in
//!    `scripta/export-public/paths.txt`.
//! 3. **Zero cross-emitter dependencies**: no crate under `emitters/<emitter>/`
//!    (including `hw-tests` harnesses and `[dev-dependencies]`) may depend on any
//!    crate belonging to a sibling `emitters/<other-emitter>/` subtree.
//!
//! When checking a historical export without `emitters/`,
//! the `crates/*` -> `emitters/*` path guard still runs while `emitters/*`
//! subtree checks return cleanly.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

fn workspace_root() -> PathBuf {
    radix_hygiene::workspace_root().expect("locate the workspace root for emitter isolation")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum DepKind {
    Normal,
    Dev,
    Build,
}

impl DepKind {
    fn is_production(self) -> bool {
        matches!(self, Self::Normal | Self::Build)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DependencyEntry {
    section: String,
    kind: DepKind,
    key: String,
    package: Option<String>,
    path: Option<String>,
    workspace_inherited: bool,
}

impl DependencyEntry {
    fn effective_package(&self) -> &str {
        self.package.as_deref().unwrap_or(&self.key)
    }

    fn describe(&self) -> String {
        let mut parts = vec![format!("{} `{}`", self.section, self.key)];
        if let Some(package) = &self.package
            && package != &self.key
        {
            parts.push(format!("(package `{package}`)"));
        }
        if let Some(path) = &self.path {
            parts.push(format!("path = \"{path}\""));
        }
        if self.workspace_inherited {
            parts.push("workspace = true".to_owned());
        }
        parts.join(" ")
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct WorkspaceDependency {
    package: Option<String>,
    path: Option<String>,
}

#[derive(Debug, Default, Clone)]
struct ParsedManifest {
    package_name: Option<String>,
    dependencies: Vec<DependencyEntry>,
    has_workspace_table: bool,
    workspace_dependencies: BTreeMap<String, WorkspaceDependency>,
}

#[derive(Debug, Clone)]
enum Section {
    TopLevel,
    Package,
    Workspace,
    WorkspaceDepsTable,
    WorkspaceDepSubtable(String),
    DepsTable(DepKind, String),
    DepSubtable(DepKind, String, String),
    Other,
}

#[derive(Debug, Clone)]
struct EmitterManifest {
    manifest_path: PathBuf,
    relative_path: String,
    emitter_name: String,
    is_hw_tests: bool,
    parsed: ParsedManifest,
}

fn display_relative(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace(std::path::MAIN_SEPARATOR, "/")
}

fn normalize_path(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Prefix(prefix) => normalized.push(prefix.as_os_str()),
            Component::RootDir => normalized.push(component.as_os_str()),
            Component::CurDir => {}
            Component::Normal(part) => normalized.push(part),
            Component::ParentDir => {
                if matches!(
                    normalized.components().next_back(),
                    Some(Component::Normal(_))
                ) {
                    normalized.pop();
                } else if !matches!(
                    normalized.components().next_back(),
                    Some(Component::RootDir | Component::Prefix(_))
                ) {
                    normalized.push(component.as_os_str());
                }
            }
        }
    }
    normalized
}

fn collect_manifests(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut manifests = Vec::new();
    collect_manifests_recursive(dir, &mut manifests)?;
    manifests.sort();
    Ok(manifests)
}

fn collect_manifests_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = fs::read_dir(dir).map_err(|err| format!("read {}: {err}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|err| format!("read entry in {}: {err}", dir.display()))?;
        let path = entry.path();
        let file_type = entry
            .file_type()
            .map_err(|err| format!("stat {}: {err}", path.display()))?;
        if file_type.is_dir() {
            if entry.file_name() == "target" {
                continue;
            }
            collect_manifests_recursive(&path, out)?;
        } else if file_type.is_file() && entry.file_name() == "Cargo.toml" {
            out.push(path);
        }
    }
    Ok(())
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (index, ch) in line.char_indices() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else if ch == '"' {
            in_double = true;
        } else if ch == '\'' {
            in_single = true;
        } else if ch == '#' {
            return &line[..index];
        }
    }
    line
}

fn update_multiline_string_state(line: &str, delimiter: &mut Option<&'static str>) -> String {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut idx = 0;
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;

    while idx < bytes.len() {
        if let Some(active) = *delimiter {
            if active == "\"\"\"" && escaped {
                escaped = false;
                idx += line[idx..]
                    .chars()
                    .next()
                    .expect("valid utf-8 boundary")
                    .len_utf8();
                continue;
            }
            if active == "\"\"\"" && bytes[idx] == b'\\' {
                escaped = true;
                idx += 1;
                continue;
            }
            if line[idx..].starts_with(active) {
                *delimiter = None;
                idx += 3;
                continue;
            }
            idx += line[idx..]
                .chars()
                .next()
                .expect("valid utf-8 boundary")
                .len_utf8();
            continue;
        }

        if in_double {
            let ch = line[idx..].chars().next().expect("valid utf-8 boundary");
            out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
            idx += ch.len_utf8();
            continue;
        }

        if in_single {
            let ch = line[idx..].chars().next().expect("valid utf-8 boundary");
            out.push(ch);
            if ch == '\'' {
                in_single = false;
            }
            idx += ch.len_utf8();
            continue;
        }

        if line[idx..].starts_with("\"\"\"") {
            *delimiter = Some("\"\"\"");
            out.push_str("\"\"");
            idx += 3;
            continue;
        }
        if line[idx..].starts_with("'''") {
            *delimiter = Some("'''");
            out.push_str("''");
            idx += 3;
            continue;
        }

        let ch = line[idx..].chars().next().expect("valid utf-8 boundary");
        if ch == '#' {
            break;
        }
        if ch == '"' {
            in_double = true;
        } else if ch == '\'' {
            in_single = true;
        }
        out.push(ch);
        idx += ch.len_utf8();
    }

    out
}

fn nesting_delta(text: &str) -> (isize, isize) {
    let mut braces = 0isize;
    let mut brackets = 0isize;
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;

    for ch in text.chars() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '{' => braces += 1,
                '}' => braces -= 1,
                '[' => brackets += 1,
                ']' => brackets -= 1,
                _ => {}
            }
        }
    }

    (braces, brackets)
}

fn split_top_level(text: &str, sep: char) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0;
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    let mut braces = 0usize;
    let mut brackets = 0usize;

    for (index, ch) in text.char_indices() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '{' => braces += 1,
                '}' => braces = braces.saturating_sub(1),
                '[' => brackets += 1,
                ']' => brackets = brackets.saturating_sub(1),
                c if c == sep && braces == 0 && brackets == 0 => {
                    parts.push(&text[start..index]);
                    start = index + c.len_utf8();
                }
                _ => {}
            }
        }
    }

    parts.push(&text[start..]);
    parts
}

fn split_once_top_level(text: &str, sep: char) -> Option<(&str, &str)> {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    let mut braces = 0usize;
    let mut brackets = 0usize;

    for (index, ch) in text.char_indices() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '{' => braces += 1,
                '}' => braces = braces.saturating_sub(1),
                '[' => brackets += 1,
                ']' => brackets = brackets.saturating_sub(1),
                c if c == sep && braces == 0 && brackets == 0 => {
                    return Some((&text[..index], &text[index + c.len_utf8()..]));
                }
                _ => {}
            }
        }
    }

    None
}

fn parse_toml_string(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if let Some(inner) = trimmed
        .strip_prefix('\'')
        .and_then(|s| s.strip_suffix('\''))
    {
        return Some(inner.to_owned());
    }
    let inner = trimmed
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))?;
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next()? {
                '\\' => out.push('\\'),
                '"' => out.push('"'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                other => {
                    out.push('\\');
                    out.push(other);
                }
            }
        } else {
            out.push(ch);
        }
    }
    Some(out)
}

fn parse_key_segments(raw: &str) -> Vec<String> {
    split_top_level(raw, '.')
        .into_iter()
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(|part| parse_toml_string(part).unwrap_or_else(|| part.to_owned()))
        .collect()
}

fn dep_kind_from_table_name(name: &str) -> Option<DepKind> {
    match name {
        "dependencies" => Some(DepKind::Normal),
        "dev-dependencies" => Some(DepKind::Dev),
        "build-dependencies" => Some(DepKind::Build),
        _ => None,
    }
}

fn classify_header(header_line: &str) -> Result<Section, String> {
    if header_line.starts_with("[[") && header_line.ends_with("]]") {
        return Ok(Section::Other);
    }
    let inner = header_line
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .map(str::trim)
        .ok_or_else(|| format!("malformed table header `{header_line}`"))?;
    let segments = parse_key_segments(inner);
    let refs: Vec<&str> = segments.iter().map(String::as_str).collect();
    let section = match refs.as_slice() {
        ["package"] => Section::Package,
        ["workspace", "dependencies"] => Section::WorkspaceDepsTable,
        ["workspace", "dependencies", dep_key] => {
            Section::WorkspaceDepSubtable((*dep_key).to_owned())
        }
        ["workspace", ..] => Section::Workspace,
        [table] => dep_kind_from_table_name(table).map_or(Section::Other, |kind| {
            Section::DepsTable(kind, header_line.to_owned())
        }),
        [table, dep_key] => dep_kind_from_table_name(table).map_or(Section::Other, |kind| {
            Section::DepSubtable(kind, header_line.to_owned(), (*dep_key).to_owned())
        }),
        ["target", _cfg, table] => dep_kind_from_table_name(table).map_or(Section::Other, |kind| {
            Section::DepsTable(kind, header_line.to_owned())
        }),
        ["target", _cfg, table, dep_key] => dep_kind_from_table_name(table)
            .map_or(Section::Other, |kind| {
                Section::DepSubtable(kind, header_line.to_owned(), (*dep_key).to_owned())
            }),
        _ => Section::Other,
    };
    Ok(section)
}

fn parse_inline_table_fields(raw: &str) -> BTreeMap<String, String> {
    let mut fields = BTreeMap::new();
    let Some(inner) = raw
        .trim()
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
    else {
        return fields;
    };
    for pair in split_top_level(inner, ',') {
        let trimmed = pair.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some((key, value)) = split_once_top_level(trimmed, '=') {
            let key_parts = parse_key_segments(key);
            if key_parts.len() == 1 {
                fields.insert(key_parts[0].clone(), value.trim().to_owned());
            }
        }
    }
    fields
}

fn upsert_dependency<'a>(
    entries: &'a mut Vec<DependencyEntry>,
    index: &mut BTreeMap<(String, DepKind, String), usize>,
    section: &str,
    kind: DepKind,
    key: &str,
) -> &'a mut DependencyEntry {
    let lookup = (section.to_owned(), kind, key.to_owned());
    let slot = *index.entry(lookup).or_insert_with(|| {
        let pos = entries.len();
        entries.push(DependencyEntry {
            section: section.to_owned(),
            kind,
            key: key.to_owned(),
            package: None,
            path: None,
            workspace_inherited: false,
        });
        pos
    });
    &mut entries[slot]
}

fn apply_dependency_value(entry: &mut DependencyEntry, value: &str) {
    let trimmed = value.trim();
    if trimmed.starts_with('{') {
        let fields = parse_inline_table_fields(trimmed);
        if let Some(path_raw) = fields.get("path")
            && let Some(path) = parse_toml_string(path_raw)
        {
            entry.path = Some(path);
        }
        if let Some(pkg_raw) = fields.get("package")
            && let Some(package) = parse_toml_string(pkg_raw)
        {
            entry.package = Some(package);
        }
        if fields
            .get("workspace")
            .is_some_and(|raw| raw.trim() == "true")
        {
            entry.workspace_inherited = true;
        }
    }
}

fn apply_dependency_field(entry: &mut DependencyEntry, field: &str, value: &str) {
    match field {
        "path" => {
            if let Some(path) = parse_toml_string(value) {
                entry.path = Some(path);
            }
        }
        "package" => {
            if let Some(package) = parse_toml_string(value) {
                entry.package = Some(package);
            }
        }
        "workspace" if value.trim() == "true" => {
            entry.workspace_inherited = true;
        }
        _ => {}
    }
}

fn apply_workspace_dependency_value(entry: &mut WorkspaceDependency, value: &str) {
    let trimmed = value.trim();
    if trimmed.starts_with('{') {
        let fields = parse_inline_table_fields(trimmed);
        if let Some(path_raw) = fields.get("path")
            && let Some(path) = parse_toml_string(path_raw)
        {
            entry.path = Some(path);
        }
        if let Some(pkg_raw) = fields.get("package")
            && let Some(package) = parse_toml_string(pkg_raw)
        {
            entry.package = Some(package);
        }
    }
}

fn apply_workspace_dependency_field(entry: &mut WorkspaceDependency, field: &str, value: &str) {
    match field {
        "path" => {
            if let Some(path) = parse_toml_string(value) {
                entry.path = Some(path);
            }
        }
        "package" => {
            if let Some(package) = parse_toml_string(value) {
                entry.package = Some(package);
            }
        }
        _ => {}
    }
}

fn parse_manifest(text: &str) -> Result<ParsedManifest, String> {
    let mut parsed = ParsedManifest::default();
    let mut dep_index: BTreeMap<(String, DepKind, String), usize> = BTreeMap::new();
    let mut section = Section::TopLevel;
    let mut multiline_delim: Option<&'static str> = None;

    let mut lines = text.lines();
    while let Some(raw_line) = lines.next() {
        let cleaned = update_multiline_string_state(raw_line, &mut multiline_delim);
        let trimmed = cleaned.trim();
        if trimmed.is_empty() {
            continue;
        }

        if trimmed.starts_with('[') && multiline_delim.is_none() {
            section = classify_header(trimmed)?;
            match &section {
                Section::Workspace | Section::WorkspaceDepsTable => {
                    parsed.has_workspace_table = true;
                }
                Section::WorkspaceDepSubtable(dep_key) => {
                    parsed.has_workspace_table = true;
                    parsed
                        .workspace_dependencies
                        .entry(dep_key.clone())
                        .or_default();
                }
                Section::DepSubtable(kind, sec_name, dep_key) => {
                    let _ = upsert_dependency(
                        &mut parsed.dependencies,
                        &mut dep_index,
                        sec_name,
                        *kind,
                        dep_key,
                    );
                }
                Section::TopLevel | Section::Package | Section::DepsTable(..) | Section::Other => {}
            }
            continue;
        }

        let Some((lhs_raw, rhs_initial)) = split_once_top_level(trimmed, '=') else {
            continue;
        };
        let mut rhs = rhs_initial.trim().to_owned();
        let (mut braces, mut brackets) = nesting_delta(&rhs);
        while braces > 0 || brackets > 0 || multiline_delim.is_some() {
            let Some(next_raw) = lines.next() else {
                return Err(format!(
                    "unterminated multiline value for `{}`",
                    lhs_raw.trim()
                ));
            };
            let next_clean = update_multiline_string_state(next_raw, &mut multiline_delim);
            let next_trimmed = next_clean.trim();
            if !next_trimmed.is_empty() {
                rhs.push(' ');
                rhs.push_str(next_trimmed);
                let (db, dk) = nesting_delta(next_trimmed);
                braces += db;
                brackets += dk;
            }
        }

        let keys = parse_key_segments(lhs_raw);
        let key_refs: Vec<&str> = keys.iter().map(String::as_str).collect();

        match &section {
            Section::TopLevel => match key_refs.as_slice() {
                ["package"] => {
                    let fields = parse_inline_table_fields(&rhs);
                    if let Some(name_raw) = fields.get("name")
                        && let Some(name) = parse_toml_string(name_raw)
                    {
                        parsed.package_name = Some(name);
                    }
                }
                ["package", "name"] => {
                    if let Some(name) = parse_toml_string(&rhs) {
                        parsed.package_name = Some(name);
                    }
                }
                ["workspace", "dependencies", dep_key] => {
                    parsed.has_workspace_table = true;
                    let entry = parsed
                        .workspace_dependencies
                        .entry((*dep_key).to_owned())
                        .or_default();
                    apply_workspace_dependency_value(entry, &rhs);
                }
                ["workspace", "dependencies", dep_key, field] => {
                    parsed.has_workspace_table = true;
                    let entry = parsed
                        .workspace_dependencies
                        .entry((*dep_key).to_owned())
                        .or_default();
                    apply_workspace_dependency_field(entry, field, &rhs);
                }
                ["workspace", ..] => {
                    parsed.has_workspace_table = true;
                }
                [table, dep_key] => {
                    if let Some(kind) = dep_kind_from_table_name(table) {
                        let sec_name = format!("[{table}]");
                        let entry = upsert_dependency(
                            &mut parsed.dependencies,
                            &mut dep_index,
                            &sec_name,
                            kind,
                            dep_key,
                        );
                        apply_dependency_value(entry, &rhs);
                    }
                }
                [table, dep_key, field] => {
                    if let Some(kind) = dep_kind_from_table_name(table) {
                        let sec_name = format!("[{table}]");
                        let entry = upsert_dependency(
                            &mut parsed.dependencies,
                            &mut dep_index,
                            &sec_name,
                            kind,
                            dep_key,
                        );
                        apply_dependency_field(entry, field, &rhs);
                    }
                }
                ["target", cfg, table, dep_key] => {
                    if let Some(kind) = dep_kind_from_table_name(table) {
                        let sec_name = format!("[target.'{cfg}'.{table}]");
                        let entry = upsert_dependency(
                            &mut parsed.dependencies,
                            &mut dep_index,
                            &sec_name,
                            kind,
                            dep_key,
                        );
                        apply_dependency_value(entry, &rhs);
                    }
                }
                ["target", cfg, table, dep_key, field] => {
                    if let Some(kind) = dep_kind_from_table_name(table) {
                        let sec_name = format!("[target.'{cfg}'.{table}]");
                        let entry = upsert_dependency(
                            &mut parsed.dependencies,
                            &mut dep_index,
                            &sec_name,
                            kind,
                            dep_key,
                        );
                        apply_dependency_field(entry, field, &rhs);
                    }
                }
                _ => {}
            },
            Section::Package => {
                if key_refs.as_slice() == ["name"]
                    && let Some(name) = parse_toml_string(&rhs)
                {
                    parsed.package_name = Some(name);
                }
            }
            Section::WorkspaceDepsTable => match key_refs.as_slice() {
                [dep_key] => {
                    let entry = parsed
                        .workspace_dependencies
                        .entry((*dep_key).to_owned())
                        .or_default();
                    apply_workspace_dependency_value(entry, &rhs);
                }
                [dep_key, field] => {
                    let entry = parsed
                        .workspace_dependencies
                        .entry((*dep_key).to_owned())
                        .or_default();
                    apply_workspace_dependency_field(entry, field, &rhs);
                }
                _ => {}
            },
            Section::WorkspaceDepSubtable(dep_key) => {
                if key_refs.len() == 1 {
                    let entry = parsed
                        .workspace_dependencies
                        .entry(dep_key.clone())
                        .or_default();
                    apply_workspace_dependency_field(entry, key_refs[0], &rhs);
                }
            }
            Section::DepsTable(kind, sec_name) => match key_refs.as_slice() {
                [dep_key] => {
                    let entry = upsert_dependency(
                        &mut parsed.dependencies,
                        &mut dep_index,
                        sec_name,
                        *kind,
                        dep_key,
                    );
                    apply_dependency_value(entry, &rhs);
                }
                [dep_key, field] => {
                    let entry = upsert_dependency(
                        &mut parsed.dependencies,
                        &mut dep_index,
                        sec_name,
                        *kind,
                        dep_key,
                    );
                    apply_dependency_field(entry, field, &rhs);
                }
                _ => {}
            },
            Section::DepSubtable(kind, sec_name, dep_key) => {
                if key_refs.len() == 1 {
                    let entry = upsert_dependency(
                        &mut parsed.dependencies,
                        &mut dep_index,
                        sec_name,
                        *kind,
                        dep_key,
                    );
                    apply_dependency_field(entry, key_refs[0], &rhs);
                }
            }
            Section::Workspace | Section::Other => {}
        }
    }

    Ok(parsed)
}

fn is_valid_crate_dir_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
}

fn unescape_regex_literal(raw: &str) -> String {
    raw.replace("\\-", "-").replace("\\.", ".")
}

/// Extract exported `crates/<name>/` directory names from `scripta/export-public/paths.txt`.
fn parse_public_crates(text: &str) -> BTreeSet<String> {
    let mut public_crates = BTreeSet::new();
    for raw_line in text.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("crates/") {
            let name = rest.split('/').next().unwrap_or("");
            if is_valid_crate_dir_name(name) {
                public_crates.insert(name.to_owned());
            }
            continue;
        }
        let Some(regex_body) = line.strip_prefix("regex:") else {
            continue;
        };
        let regex_body = regex_body.strip_prefix('^').unwrap_or(regex_body);
        let regex_body = regex_body.strip_prefix('/').unwrap_or(regex_body);
        let Some(after_crates) = regex_body.strip_prefix("crates/") else {
            continue;
        };
        if let Some(group_rest) = after_crates.strip_prefix('(') {
            if let Some(close_idx) = group_rest.find(')') {
                let inner = &group_rest[..close_idx];
                let inner = inner.strip_prefix("?:").unwrap_or(inner);
                for branch in inner.split('|') {
                    let candidate = unescape_regex_literal(branch);
                    if is_valid_crate_dir_name(&candidate) {
                        public_crates.insert(candidate);
                    }
                }
            }
        } else {
            let end = after_crates
                .find(['/', '(', '$'])
                .unwrap_or(after_crates.len());
            let candidate = unescape_regex_literal(&after_crates[..end]);
            if is_valid_crate_dir_name(&candidate) {
                public_crates.insert(candidate);
            }
        }
    }
    public_crates
}

fn load_emitter_manifests(root: &Path) -> Result<Vec<EmitterManifest>, Vec<String>> {
    let emitters_dir = root.join("emitters");
    if !emitters_dir.is_dir() {
        return Ok(Vec::new());
    }
    let paths = match collect_manifests(&emitters_dir) {
        Ok(paths) => paths,
        Err(err) => return Err(vec![err]),
    };

    let mut result = Vec::with_capacity(paths.len());
    let mut errors = Vec::new();
    for manifest_path in paths {
        let relative_path = display_relative(root, &manifest_path);
        let Ok(under_emitters) = manifest_path.strip_prefix(&emitters_dir) else {
            errors.push(format!("{relative_path}: failed to strip emitters/ prefix"));
            continue;
        };
        let components: Vec<String> = under_emitters
            .components()
            .filter_map(|component| match component {
                Component::Normal(part) => Some(part.to_string_lossy().into_owned()),
                _ => None,
            })
            .collect();
        if components.len() < 2 {
            errors.push(format!(
                "{relative_path}: emitter Cargo.toml must live inside emitters/<emitter>/"
            ));
            continue;
        }
        let emitter_name = components[0].clone();
        // Only the actual hardware harness manifest is exempt, not nested crates.
        let is_hw_tests = components.len() == 3 && components[1] == "hw-tests";
        let text = match fs::read_to_string(&manifest_path) {
            Ok(text) => text,
            Err(err) => {
                errors.push(format!("{relative_path}: failed to read manifest: {err}"));
                continue;
            }
        };
        let parsed = match parse_manifest(&text) {
            Ok(parsed) => parsed,
            Err(err) => {
                errors.push(format!("{relative_path}: failed to parse manifest: {err}"));
                continue;
            }
        };
        if parsed.package_name.is_none() {
            errors.push(format!("{relative_path}: missing `[package] name`"));
            continue;
        }
        result.push(EmitterManifest {
            manifest_path,
            relative_path,
            emitter_name,
            is_hw_tests,
            parsed,
        });
    }

    if errors.is_empty() {
        Ok(result)
    } else {
        Err(errors)
    }
}

fn load_crate_package_dirs(root: &Path) -> Result<BTreeMap<String, String>, Vec<String>> {
    let crates_dir = root.join("crates");
    let manifests = match collect_manifests(&crates_dir) {
        Ok(manifests) => manifests,
        Err(err) => return Err(vec![err]),
    };
    let mut map = BTreeMap::new();
    let mut errors = Vec::new();
    for manifest_path in manifests {
        let Ok(under_crates) = manifest_path.strip_prefix(&crates_dir) else {
            continue;
        };
        let components: Vec<String> = under_crates
            .components()
            .filter_map(|component| match component {
                Component::Normal(part) => Some(part.to_string_lossy().into_owned()),
                _ => None,
            })
            .collect();
        // Only register top-level `crates/<name>/Cargo.toml` packages.
        if components.len() != 2 {
            continue;
        }
        let dir_name = components[0].clone();
        let text = match fs::read_to_string(&manifest_path) {
            Ok(text) => text,
            Err(err) => {
                errors.push(format!(
                    "{}: failed to read manifest: {err}",
                    display_relative(root, &manifest_path)
                ));
                continue;
            }
        };
        match parse_manifest(&text) {
            Ok(parsed) => {
                if let Some(pkg_name) = parsed.package_name {
                    map.insert(pkg_name, dir_name);
                }
            }
            Err(err) => errors.push(format!(
                "{}: failed to parse manifest: {err}",
                display_relative(root, &manifest_path)
            )),
        }
    }
    if errors.is_empty() {
        Ok(map)
    } else {
        Err(errors)
    }
}

fn resolve_workspace_relative(
    normalized_root: &Path,
    manifest_path: &Path,
    dep_path: &str,
) -> Option<PathBuf> {
    let manifest_dir = manifest_path.parent()?;
    let resolved = normalize_path(&manifest_dir.join(dep_path));
    resolved
        .strip_prefix(normalized_root)
        .ok()
        .map(Path::to_path_buf)
}

fn path_components_lossy(path: &Path) -> Vec<String> {
    path.components()
        .filter_map(|component| match component {
            Component::Normal(part) => Some(part.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect()
}

struct ResolvedDependency {
    effective_package: String,
    /// `Some(Ok(rel))` when a path resolves inside the workspace root;
    /// `Some(Err(raw))` when a path escapes the workspace root;
    /// `None` when no `path = "..."` is declared (neither locally nor in `[workspace.dependencies]`).
    resolved_path: Option<Result<PathBuf, String>>,
    description: String,
}

struct WorkspaceManifestCache {
    root: PathBuf,
    normalized_root: PathBuf,
    entries: BTreeMap<PathBuf, Result<ParsedManifest, String>>,
}

impl WorkspaceManifestCache {
    fn new(root: &Path) -> Self {
        Self {
            root: root.to_path_buf(),
            normalized_root: normalize_path(root),
            entries: BTreeMap::new(),
        }
    }

    fn load_manifest(&mut self, manifest_path: &Path) -> Result<&ParsedManifest, String> {
        let key = normalize_path(manifest_path);
        if !self.entries.contains_key(&key) {
            let rel = display_relative(&self.root, manifest_path);
            let loaded = fs::read_to_string(manifest_path)
                .map_err(|err| format!("{rel}: failed to read manifest: {err}"))
                .and_then(|text| {
                    parse_manifest(&text)
                        .map_err(|err| format!("{rel}: failed to parse manifest: {err}"))
                });
            self.entries.insert(key.clone(), loaded);
        }
        self.entries
            .get(&key)
            .expect("manifest cached")
            .as_ref()
            .map_err(Clone::clone)
    }

    /// Locate the nearest owning workspace manifest for `member_manifest` (from its own directory
    /// upward to `self.root`) and look up `dep_key` in its `[workspace.dependencies]`.
    fn resolve_workspace_dep(
        &mut self,
        member_manifest: &Path,
        dep_key: &str,
    ) -> Result<Option<(PathBuf, WorkspaceDependency)>, String> {
        let mut cursor = member_manifest.parent().map(normalize_path);
        while let Some(dir) = cursor {
            let candidate = dir.join("Cargo.toml");
            if candidate.is_file() {
                let parsed = self.load_manifest(&candidate)?;
                if parsed.has_workspace_table {
                    return Ok(parsed
                        .workspace_dependencies
                        .get(dep_key)
                        .cloned()
                        .map(|dep| (candidate, dep)));
                }
            }
            if dir == self.normalized_root {
                break;
            }
            cursor = dir.parent().map(Path::to_path_buf);
        }
        Ok(None)
    }

    fn resolve_dependency(
        &mut self,
        manifest_path: &Path,
        manifest_rel: &str,
        dep: &DependencyEntry,
    ) -> Result<ResolvedDependency, String> {
        if !dep.workspace_inherited {
            let resolved_path = dep.path.as_ref().map(|dep_path| {
                resolve_workspace_relative(&self.normalized_root, manifest_path, dep_path)
                    .ok_or_else(|| dep_path.clone())
            });
            return Ok(ResolvedDependency {
                effective_package: dep.effective_package().to_owned(),
                resolved_path,
                description: dep.describe(),
            });
        }

        let Some((ws_manifest, ws_dep)) = self.resolve_workspace_dep(manifest_path, &dep.key)?
        else {
            return Err(format!(
                "{manifest_rel}: {} uses `workspace = true` but `{}` is not declared in any owning `[workspace.dependencies]`",
                dep.describe(),
                dep.key,
            ));
        };

        let effective_package = dep
            .package
            .as_deref()
            .or(ws_dep.package.as_deref())
            .unwrap_or(&dep.key)
            .to_owned();

        let resolved_path = if let Some(local_path) = &dep.path {
            Some(
                resolve_workspace_relative(&self.normalized_root, manifest_path, local_path)
                    .ok_or_else(|| local_path.clone()),
            )
        } else {
            ws_dep.path.as_ref().map(|ws_path| {
                resolve_workspace_relative(&self.normalized_root, &ws_manifest, ws_path)
                    .ok_or_else(|| ws_path.clone())
            })
        };

        let ws_rel = display_relative(&self.root, &ws_manifest);
        let mut parts = vec![dep.describe()];
        if let Some(pkg) = &ws_dep.package
            && pkg != &dep.key
            && dep.package.is_none()
        {
            parts.push(format!("(workspace package `{pkg}`)"));
        }
        if let Some(ws_path) = &ws_dep.path
            && dep.path.is_none()
        {
            parts.push(format!("(workspace path = \"{ws_path}\" in {ws_rel})"));
        } else {
            parts.push(format!("(from {ws_rel} [workspace.dependencies])"));
        }
        let description = parts.join(" ");

        Ok(ResolvedDependency {
            effective_package,
            resolved_path,
            description,
        })
    }
}

/// Invariant 1: No `Cargo.toml` under `crates/` may depend on any crate under `emitters/`.
fn check_crates_to_emitters(root: &Path) -> Vec<String> {
    let mut ws_cache = WorkspaceManifestCache::new(root);
    let crates_dir = root.join("crates");
    let crate_manifests = match collect_manifests(&crates_dir) {
        Ok(manifests) if !manifests.is_empty() => manifests,
        Ok(_) => {
            return vec![format!(
                "{}: no Cargo.toml manifests found under crates/",
                crates_dir.display()
            )];
        }
        Err(err) => return vec![err],
    };

    let emitter_manifests = match load_emitter_manifests(root) {
        Ok(manifests) => manifests,
        Err(errors) => return errors,
    };
    let emitter_packages: BTreeMap<String, String> = emitter_manifests
        .iter()
        .filter_map(|manifest| {
            manifest
                .parsed
                .package_name
                .as_ref()
                .map(|name| (name.clone(), manifest.relative_path.clone()))
        })
        .collect();

    let mut violations = Vec::new();
    for manifest_path in crate_manifests {
        let rel = display_relative(root, &manifest_path);
        let text = match fs::read_to_string(&manifest_path) {
            Ok(text) => text,
            Err(err) => {
                violations.push(format!("{rel}: failed to read manifest: {err}"));
                continue;
            }
        };
        let parsed = match parse_manifest(&text) {
            Ok(parsed) => parsed,
            Err(err) => {
                violations.push(format!("{rel}: failed to parse manifest: {err}"));
                continue;
            }
        };

        for dep in &parsed.dependencies {
            let resolved = match ws_cache.resolve_dependency(&manifest_path, &rel, dep) {
                Ok(resolved) => resolved,
                Err(err) => {
                    violations.push(err);
                    continue;
                }
            };
            let mut reported = false;
            if let Some(Ok(workspace_rel)) = &resolved.resolved_path {
                let parts = path_components_lossy(workspace_rel);
                if parts.first().is_some_and(|first| first == "emitters") {
                    violations.push(format!(
                        "{rel}: {} resolves under `emitters/` (`{}`); crates/* must never depend on emitters/*",
                        resolved.description,
                        workspace_rel
                            .to_string_lossy()
                            .replace(std::path::MAIN_SEPARATOR, "/"),
                    ));
                    reported = true;
                }
            }

            if !reported
                && let Some(emitter_manifest) = emitter_packages.get(&resolved.effective_package)
            {
                violations.push(format!(
                    "{rel}: {} names emitter package `{}` (defined in {emitter_manifest}); crates/* must never depend on emitters/*",
                    resolved.description, resolved.effective_package,
                ));
            }
        }
    }

    violations
}

/// Invariant 2: Every production dependency of every non-`hw-tests` crate under `emitters/*`
/// that targets the workspace must stay inside the same `emitters/<emitter>/` subtree or
/// resolve to a crate exported to public `faberlang/faber` in `scripta/export-public/paths.txt`.
fn check_emitters_production_deps(root: &Path) -> Vec<String> {
    if !root.join("emitters").is_dir() {
        return Vec::new();
    }
    let emitter_manifests = match load_emitter_manifests(root) {
        Ok(manifests) => manifests,
        Err(errors) => return errors,
    };
    // Pure Faber packages have no Cargo edges. Only a Rust emitter needs
    // the legacy public crate policy. A missing policy still fails closed there.
    if emitter_manifests.is_empty() {
        return Vec::new();
    }
    let mut ws_cache = WorkspaceManifestCache::new(root);

    let paths_txt = root.join("scripta/export-public/paths.txt");
    let paths_content = match fs::read_to_string(&paths_txt) {
        Ok(content) => content,
        Err(err) => {
            return vec![format!(
                "scripta/export-public/paths.txt: required when emitters/ is present ({err})"
            )];
        }
    };
    let public_crates = parse_public_crates(&paths_content);
    if public_crates.is_empty() {
        return vec![
            "scripta/export-public/paths.txt: parsed zero public crates/* entries".to_owned(),
        ];
    }

    let crate_package_dirs = match load_crate_package_dirs(root) {
        Ok(map) => map,
        Err(errors) => return errors,
    };
    let emitter_owners: BTreeMap<String, (String, String)> = emitter_manifests
        .iter()
        .filter_map(|manifest| {
            manifest.parsed.package_name.as_ref().map(|name| {
                (
                    name.clone(),
                    (
                        manifest.emitter_name.clone(),
                        manifest.relative_path.clone(),
                    ),
                )
            })
        })
        .collect();

    let mut violations = Vec::new();
    for emitter in &emitter_manifests {
        if emitter.is_hw_tests {
            continue;
        }
        for dep in emitter
            .parsed
            .dependencies
            .iter()
            .filter(|dep| dep.kind.is_production())
        {
            let resolved = match ws_cache.resolve_dependency(
                &emitter.manifest_path,
                &emitter.relative_path,
                dep,
            ) {
                Ok(resolved) => resolved,
                Err(err) => {
                    violations.push(err);
                    continue;
                }
            };
            match &resolved.resolved_path {
                Some(Err(_)) => {
                    violations.push(format!(
                        "{}: {} escapes the workspace root; emitter production dependencies must target the same emitters/{}/ subtree or a public crates/* crate",
                        emitter.relative_path, resolved.description, emitter.emitter_name,
                    ));
                }
                Some(Ok(workspace_rel)) => {
                    let parts = path_components_lossy(workspace_rel);
                    match parts.as_slice() {
                        [first, target_emitter, ..] if first == "emitters" => {
                            if target_emitter != &emitter.emitter_name {
                                violations.push(format!(
                                    "{}: {} crosses into sibling emitter `emitters/{target_emitter}/`; emitter production dependencies must stay inside `emitters/{}/`",
                                    emitter.relative_path,
                                    resolved.description,
                                    emitter.emitter_name,
                                ));
                            }
                        }
                        [first, crate_dir] if first == "crates" => {
                            if !public_crates.contains(crate_dir) {
                                violations.push(format!(
                                    "{}: {} targets private-only crate `crates/{crate_dir}` (not exported in scripta/export-public/paths.txt)",
                                    emitter.relative_path, resolved.description,
                                ));
                            }
                        }
                        _ => {
                            violations.push(format!(
                                "{}: {} resolves to `{}` which is neither inside `emitters/{}/` nor a public `crates/<name>` crate",
                                emitter.relative_path,
                                resolved.description,
                                workspace_rel
                                    .to_string_lossy()
                                    .replace(std::path::MAIN_SEPARATOR, "/"),
                                emitter.emitter_name,
                            ));
                        }
                    }
                }
                None => {
                    let pkg = resolved.effective_package.as_str();
                    if let Some((owner_emitter, owner_manifest)) = emitter_owners.get(pkg) {
                        if owner_emitter != &emitter.emitter_name {
                            violations.push(format!(
                                "{}: {} names sibling emitter package `{pkg}` (owned by `emitters/{owner_emitter}/` at {owner_manifest})",
                                emitter.relative_path, resolved.description,
                            ));
                        }
                    } else if let Some(crate_dir) = crate_package_dirs.get(pkg)
                        && !public_crates.contains(crate_dir)
                    {
                        violations.push(format!(
                            "{}: {} names private-only workspace crate `{pkg}` (`crates/{crate_dir}`, not exported in scripta/export-public/paths.txt)",
                            emitter.relative_path, resolved.description,
                        ));
                    }
                }
            }
        }
    }

    violations
}

/// Invariant 3: No crate under `emitters/<emitter>/` (including `[dev-dependencies]` and
/// `hw-tests` crates) may depend on a sibling `emitters/<other-emitter>/` crate.
fn check_cross_emitter_deps(root: &Path) -> Vec<String> {
    if !root.join("emitters").is_dir() {
        return Vec::new();
    }
    let mut ws_cache = WorkspaceManifestCache::new(root);
    let emitter_manifests = match load_emitter_manifests(root) {
        Ok(manifests) => manifests,
        Err(errors) => return errors,
    };
    let emitter_owners: BTreeMap<String, (String, String)> = emitter_manifests
        .iter()
        .filter_map(|manifest| {
            manifest.parsed.package_name.as_ref().map(|name| {
                (
                    name.clone(),
                    (
                        manifest.emitter_name.clone(),
                        manifest.relative_path.clone(),
                    ),
                )
            })
        })
        .collect();

    let mut violations = Vec::new();
    for emitter in &emitter_manifests {
        for dep in &emitter.parsed.dependencies {
            let resolved = match ws_cache.resolve_dependency(
                &emitter.manifest_path,
                &emitter.relative_path,
                dep,
            ) {
                Ok(resolved) => resolved,
                Err(err) => {
                    violations.push(err);
                    continue;
                }
            };
            let mut reported = false;
            if let Some(Ok(workspace_rel)) = &resolved.resolved_path {
                let parts = path_components_lossy(workspace_rel);
                if let [first, target_emitter, ..] = parts.as_slice()
                    && first == "emitters"
                    && target_emitter != &emitter.emitter_name
                {
                    violations.push(format!(
                        "{}: {} crosses from `emitters/{}/` into sibling emitter `emitters/{target_emitter}/`",
                        emitter.relative_path, resolved.description, emitter.emitter_name,
                    ));
                    reported = true;
                }
            }

            if !reported
                && let Some((owner_emitter, owner_manifest)) =
                    emitter_owners.get(&resolved.effective_package)
                && owner_emitter != &emitter.emitter_name
            {
                violations.push(format!(
                    "{}: {} names sibling emitter package `{}` (owned by `emitters/{owner_emitter}/` at {owner_manifest})",
                    emitter.relative_path, resolved.description, resolved.effective_package,
                ));
            }
        }
    }

    violations
}

// ---------------------------------------------------------------------------
// Live workspace enforcement tests
// ---------------------------------------------------------------------------

#[test]
fn crates_have_no_dependencies_on_emitters() {
    let violations = check_crates_to_emitters(&workspace_root());
    assert!(
        violations.is_empty(),
        "crates/* -> emitters/* isolation violations:\n{}",
        violations.join("\n")
    );
}

#[test]
fn emitters_production_dependencies_are_public_or_same_subtree() {
    let violations = check_emitters_production_deps(&workspace_root());
    assert!(
        violations.is_empty(),
        "emitters/* production dependency boundary violations:\n{}",
        violations.join("\n")
    );
}

#[test]
fn emitters_have_no_cross_emitter_dependencies() {
    let violations = check_cross_emitter_deps(&workspace_root());
    assert!(
        violations.is_empty(),
        "cross-emitter coupling violations:\n{}",
        violations.join("\n")
    );
}

// ---------------------------------------------------------------------------
// Synthetic fixture and parser unit tests
// ---------------------------------------------------------------------------

fn fixture_workspace(name: &str) -> PathBuf {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("emitter-isolation-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("create fixture workspace root");
    root
}

fn write_file(root: &Path, relative: &str, contents: &str) {
    let path = root.join(relative);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent directory");
    }
    fs::write(path, contents).expect("write fixture file");
}

fn seed_minimal_workspace(name: &str) -> PathBuf {
    let root = fixture_workspace(name);
    write_file(
        &root,
        "scripta/export-public/paths.txt",
        "crates/radix-kir/\n\
         regex:^crates/radix-kir-math/(?!tests/private\\.rs$)\n\
         regex:^crates/(radix-abi|radix-host-abi)/\n",
    );
    write_file(
        &root,
        "crates/radix-kir/Cargo.toml",
        "[package]\nname = \"radix-kir\"\nversion = \"0.1.0\"\n",
    );
    write_file(
        &root,
        "crates/radix-kir-math/Cargo.toml",
        "[package]\nname = \"radix-kir-math\"\nversion = \"0.1.0\"\n",
    );
    write_file(
        &root,
        "crates/radix-device-cuda/Cargo.toml",
        "[package]\nname = \"radix-device-cuda\"\nversion = \"0.1.0\"\n",
    );
    write_file(
        &root,
        "emitters/faber-emit-cuda/Cargo.toml",
        "[package]\nname = \"faber-emit-cuda\"\nversion = \"0.1.0\"\n\n\
         [dependencies]\nradix-kir = { path = \"../../crates/radix-kir\" }\n",
    );
    write_file(
        &root,
        "emitters/faber-emit-metal/Cargo.toml",
        "[package]\nname = \"faber-emit-metal\"\nversion = \"0.1.0\"\n\n\
         [dependencies]\nradix-kir = { path = \"../../crates/radix-kir\" }\n",
    );
    root
}

#[test]
fn parses_public_crates_from_paths_txt_variants() {
    let sample = "\
        # comment line\n\
        crates/radix-lexer/\n\
        crates/radix-kir/\n\
        regex:^crates/radix-types/(?!src/private_test\\.rs$)\n\
        regex:^crates/(hygiene-ratchet|radix-hygiene)/(?!tests/x\\.rs$)\n\
        regex:^crates/(?:radix-host-abi|radix-abi)/\n\
        regex:^crates/radix/(Cargo\\.toml|src/lib\\.rs)$\n\
        runtime/clif/\n\
        corpus/behavior/\n";
    let parsed = parse_public_crates(sample);
    for expected in [
        "radix-lexer",
        "radix-kir",
        "radix-types",
        "hygiene-ratchet",
        "radix-hygiene",
        "radix-host-abi",
        "radix-abi",
        "radix",
    ] {
        assert!(
            parsed.contains(expected),
            "expected `{expected}` in {parsed:?}"
        );
    }
    assert!(!parsed.contains("clif"));
    assert!(!parsed.contains("radix-device-cuda"));
}

#[test]
fn parses_non_ascii_multiline_descriptions() {
    for description in [
        "\"\"\"café 🦀\n[dependencies]\nfake = \"1\"\n\"\"\"",
        "'''café 🦀\n[dependencies]\nfake = \"1\"\n'''",
    ] {
        let manifest = format!(
            "[package]\nname = \"sample\"\ndescription = {description}\n[dependencies]\nreal = \"1\"\n"
        );
        let parsed = parse_manifest(&manifest).expect("manifest parses");
        assert_eq!(parsed.package_name.as_deref(), Some("sample"));
        assert!(parsed.dependencies.iter().any(|dep| dep.key == "real"));
        assert!(!parsed.dependencies.iter().any(|dep| dep.key == "fake"));
    }
}

#[test]
fn parses_target_subtable_multiline_and_renamed_dependencies() {
    let manifest = r#"
[package]
name = "sample"
description = """
[dependencies]
fake-dep = { path = "../../emitters/faber-emit-cuda" }
"""

[dependencies]
plain = "1.0"
aliased = {
    package = "faber-emit-cuda",
    path = "../../emitters/faber-emit-cuda", # inline comment
}
dotted.path = "../../emitters/faber-emit-metal"
dotted.package = "faber-emit-metal"

[target.'cfg(target_os = "macos")'.dev-dependencies]
dev_metal = { path = "../../emitters/faber-emit-metal" }

[target.'cfg(unix)'.build-dependencies.build_amd]
package = "radix-kir-llvm"
path = "../../emitters/faber-emit-amd/crates/radix-kir-llvm"
"#;

    let parsed = parse_manifest(manifest).expect("manifest parses");
    assert_eq!(parsed.package_name.as_deref(), Some("sample"));
    assert!(
        !parsed.dependencies.iter().any(|dep| dep.key == "fake-dep"),
        "triple-quoted description must not create fake dependencies"
    );

    let aliased = parsed
        .dependencies
        .iter()
        .find(|dep| dep.key == "aliased")
        .expect("aliased dependency parsed");
    assert_eq!(aliased.kind, DepKind::Normal);
    assert_eq!(aliased.effective_package(), "faber-emit-cuda");
    assert_eq!(
        aliased.path.as_deref(),
        Some("../../emitters/faber-emit-cuda")
    );

    let dotted = parsed
        .dependencies
        .iter()
        .find(|dep| dep.key == "dotted")
        .expect("dotted dependency parsed");
    assert_eq!(dotted.effective_package(), "faber-emit-metal");
    assert_eq!(
        dotted.path.as_deref(),
        Some("../../emitters/faber-emit-metal")
    );

    let dev_metal = parsed
        .dependencies
        .iter()
        .find(|dep| dep.key == "dev_metal")
        .expect("target dev-dependency parsed");
    assert_eq!(dev_metal.kind, DepKind::Dev);
    assert_eq!(
        dev_metal.path.as_deref(),
        Some("../../emitters/faber-emit-metal")
    );

    let build_amd = parsed
        .dependencies
        .iter()
        .find(|dep| dep.key == "build_amd")
        .expect("target build-dependency subtable parsed");
    assert_eq!(build_amd.kind, DepKind::Build);
    assert_eq!(build_amd.effective_package(), "radix-kir-llvm");
    assert_eq!(
        build_amd.path.as_deref(),
        Some("../../emitters/faber-emit-amd/crates/radix-kir-llvm")
    );
}

#[test]
fn rejects_crate_dependencies_on_emitters_across_all_sections() {
    let root = seed_minimal_workspace("crate-to-emitter");
    write_file(
        &root,
        "crates/radix-bad/Cargo.toml",
        "[package]\nname = \"radix-bad\"\n\n\
         [dependencies]\n\
         cuda_by_path = { path = \"../../emitters/faber-emit-cuda\" }\n\n\
         [dev-dependencies]\n\
         faber-emit-metal = \"0.1\"\n\n\
         [build-dependencies]\n\
         renamed = { package = \"faber-emit-cuda\", version = \"0.1\" }\n\n\
         [target.'cfg(unix)'.dev-dependencies]\n\
         target_cuda = { path = \"../../emitters/faber-emit-cuda\" }\n",
    );

    let violations = check_crates_to_emitters(&root);
    assert_eq!(
        violations.len(),
        4,
        "expected 4 violations across sections, got:\n{}",
        violations.join("\n")
    );
    assert!(violations.iter().any(|v| v.contains("cuda_by_path")));
    assert!(violations.iter().any(|v| v.contains("faber-emit-metal")));
    assert!(violations.iter().any(|v| v.contains("renamed")));
    assert!(violations.iter().any(|v| v.contains("target_cuda")));
}

#[test]
fn rejects_emitter_production_dependency_on_private_crate() {
    let root = seed_minimal_workspace("emitter-private-prod");
    write_file(
        &root,
        "emitters/faber-emit-cuda/Cargo.toml",
        "[package]\nname = \"faber-emit-cuda\"\n\n\
         [dependencies]\n\
         radix-kir = { path = \"../../crates/radix-kir\" }\n\
         radix-device-cuda = { path = \"../../crates/radix-device-cuda\" }\n\n\
         [target.'cfg(unix)'.build-dependencies]\n\
         private_by_name = { package = \"radix-device-cuda\", version = \"0.1\" }\n",
    );

    let violations = check_emitters_production_deps(&root);
    assert_eq!(
        violations.len(),
        2,
        "expected 2 private production dependency violations, got:\n{}",
        violations.join("\n")
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("crates/radix-device-cuda"))
    );
    assert!(violations.iter().any(|v| v.contains("private_by_name")));
}

fn relative_path_up(levels: usize, target: &str) -> String {
    let mut parts = vec![".."; levels];
    parts.push(target);
    parts.join("/")
}

#[test]
fn allows_same_subtree_public_crates_and_hw_tests_private_deps() {
    let root = seed_minimal_workspace("emitter-allowed");
    write_file(
        &root,
        "emitters/faber-emit-amd/Cargo.toml",
        "[package]\nname = \"faber-emit-amd\"\n\n\
         [dependencies]\n\
         radix-kir = { path = \"../../crates/radix-kir\" }\n\
         radix-kir-math = { path = \"../../crates/radix-kir-math\" }\n\
         radix-amd = { path = \"crates/radix-amd\" }\n\
         serde = \"1\"\n",
    );
    let kir_from_amd_subcrate = relative_path_up(4, "crates/radix-kir");
    write_file(
        &root,
        "emitters/faber-emit-amd/crates/radix-amd/Cargo.toml",
        &format!(
            "[package]\nname = \"radix-amd\"\n\n\
             [dependencies]\n\
             radix-kir = {{ path = \"{kir_from_amd_subcrate}\" }}\n"
        ),
    );
    let cuda_rt_from_hw_tests = relative_path_up(3, "crates/radix-device-cuda");
    write_file(
        &root,
        "emitters/faber-emit-cuda/hw-tests/Cargo.toml",
        &format!(
            "[package]\nname = \"faber-emit-cuda-hw-tests\"\n\n\
             [dependencies]\n\
             faber-emit-cuda = {{ path = \"..\" }}\n\
             radix-device-cuda = {{ path = \"{cuda_rt_from_hw_tests}\" }}\n"
        ),
    );

    assert_eq!(check_crates_to_emitters(&root), Vec::<String>::new());
    assert_eq!(check_emitters_production_deps(&root), Vec::<String>::new());
    assert_eq!(check_cross_emitter_deps(&root), Vec::<String>::new());
}

#[test]
fn hw_tests_exemption_is_limited_to_harness_manifest() {
    let root = seed_minimal_workspace("hw-tests-exemption-scope");
    for (path, name) in [
        ("emitters/faber-emit-cuda/hw-tests/Cargo.toml", "harness"),
        (
            "emitters/faber-emit-cuda/hw-tests/nested/Cargo.toml",
            "nested",
        ),
        (
            "emitters/faber-emit-cuda/crates/hw-tests/Cargo.toml",
            "unrelated",
        ),
    ] {
        write_file(
            &root,
            path,
            &format!(
                "[package]\nname = \"{name}\"\n\n[dependencies]\nprivate = {{ package = \"radix-device-cuda\", version = \"0.1\" }}\n"
            ),
        );
    }
    let violations = check_emitters_production_deps(&root);
    assert_eq!(violations.len(), 2, "{}", violations.join("\n"));
    assert!(
        violations
            .iter()
            .any(|v| v.contains("hw-tests/nested/Cargo.toml"))
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("crates/hw-tests/Cargo.toml"))
    );
}

#[test]
fn rejects_cross_emitter_production_dev_and_hw_tests_dependencies() {
    let root = seed_minimal_workspace("cross-emitter");
    write_file(
        &root,
        "emitters/faber-emit-metal/Cargo.toml",
        "[package]\nname = \"faber-emit-metal\"\n\n\
         [dependencies]\n\
         radix-kir = { path = \"../../crates/radix-kir\" }\n\
         faber-emit-cuda = { path = \"../faber-emit-cuda\" }\n\n\
         [dev-dependencies]\n\
         cuda_dev = { package = \"faber-emit-cuda\", version = \"0.1\" }\n",
    );
    write_file(
        &root,
        "emitters/faber-emit-metal/hw-tests/Cargo.toml",
        "[package]\nname = \"faber-emit-metal-hw-tests\"\n\n\
         [dev-dependencies]\n\
         sibling_cuda = { path = \"../../faber-emit-cuda\" }\n",
    );

    let prod_violations = check_emitters_production_deps(&root);
    assert_eq!(
        prod_violations.len(),
        1,
        "expected 1 cross-emitter production violation, got:\n{}",
        prod_violations.join("\n")
    );
    assert!(prod_violations[0].contains("emitters/faber-emit-cuda/"));

    let cross_violations = check_cross_emitter_deps(&root);
    assert_eq!(
        cross_violations.len(),
        3,
        "expected 3 cross-emitter violations (prod + dev + hw-tests), got:\n{}",
        cross_violations.join("\n")
    );
    assert!(
        cross_violations
            .iter()
            .any(|v| v.contains("faber-emit-cuda"))
    );
    assert!(cross_violations.iter().any(|v| v.contains("cuda_dev")));
    assert!(cross_violations.iter().any(|v| v.contains("sibling_cuda")));
}

#[test]
fn public_export_without_emitters_dir_passes_cleanly_and_still_guards_crates() {
    let root = fixture_workspace("public-export");
    write_file(
        &root,
        "crates/radix-kir/Cargo.toml",
        "[package]\nname = \"radix-kir\"\nversion = \"0.1.0\"\n",
    );

    assert_eq!(check_crates_to_emitters(&root), Vec::<String>::new());
    assert_eq!(check_emitters_production_deps(&root), Vec::<String>::new());
    assert_eq!(check_cross_emitter_deps(&root), Vec::<String>::new());

    write_file(
        &root,
        "crates/radix-bad/Cargo.toml",
        "[package]\nname = \"radix-bad\"\n\n\
         [dependencies]\n\
         leaked = { path = \"../../emitters/faber-emit-cuda\" }\n",
    );
    let violations = check_crates_to_emitters(&root);
    assert_eq!(
        violations.len(),
        1,
        "expected path guard to fire even without emitters/: {violations:?}"
    );
    assert!(violations[0].contains("leaked"));
}

#[test]
fn rejects_workspace_inherited_dependencies_across_all_three_invariants() {
    let root = seed_minimal_workspace("workspace-inherited");
    write_file(
        &root,
        "Cargo.toml",
        "[workspace]\n\
         members = [\n\
             \"crates/radix-kir\",\n\
             \"crates/radix-kir-math\",\n\
             \"crates/radix-device-cuda\",\n\
             \"crates/radix-ws-bad\",\n\
             \"emitters/faber-emit-cuda\",\n\
             \"emitters/faber-emit-metal\",\n\
         ]\n\n\
         [workspace.dependencies]\n\
         public_kir = { package = \"radix-kir\", path = \"crates/radix-kir\" }\n\
         cuda_plugin = { package = \"faber-emit-cuda\", path = \"emitters/faber-emit-cuda\" }\n\
         cuda_plugin_by_name = { package = \"faber-emit-cuda\", version = \"0.1\" }\n\
         private_cuda_rt = { package = \"radix-device-cuda\", path = \"crates/radix-device-cuda\" }\n\
         serde = \"1\"\n",
    );
    write_file(
        &root,
        "crates/radix-ws-bad/Cargo.toml",
        "[package]\nname = \"radix-ws-bad\"\n\n\
         [dependencies]\n\
         public_kir = { workspace = true }\n\
         cuda_plugin.workspace = true\n\n\
         [dev-dependencies]\n\
         cuda_plugin_by_name = { workspace = true }\n\n\
         [build-dependencies]\n\
         missing_ws_dep.workspace = true\n",
    );
    write_file(
        &root,
        "emitters/faber-emit-metal/Cargo.toml",
        "[package]\nname = \"faber-emit-metal\"\n\n\
         [dependencies]\n\
         public_kir = { workspace = true }\n\
         serde.workspace = true\n\
         private_cuda_rt = { workspace = true }\n\n\
         [dev-dependencies]\n\
         cuda_plugin = { workspace = true }\n",
    );

    let crate_violations = check_crates_to_emitters(&root);
    assert_eq!(
        crate_violations.len(),
        3,
        "expected 3 workspace-inherited violations in crates/* (path, name, unresolved), got:\n{}",
        crate_violations.join("\n")
    );
    assert!(crate_violations.iter().any(|v| v.contains("cuda_plugin")));
    assert!(
        crate_violations
            .iter()
            .any(|v| v.contains("cuda_plugin_by_name"))
    );
    assert!(
        crate_violations
            .iter()
            .any(|v| v.contains("missing_ws_dep") && v.contains("[workspace.dependencies]"))
    );

    let prod_violations = check_emitters_production_deps(&root);
    assert_eq!(
        prod_violations.len(),
        1,
        "expected 1 workspace-inherited private production violation in emitters/*, got:\n{}",
        prod_violations.join("\n")
    );
    assert!(
        prod_violations[0].contains("private_cuda_rt")
            && prod_violations[0].contains("crates/radix-device-cuda")
    );

    let cross_violations = check_cross_emitter_deps(&root);
    assert_eq!(
        cross_violations.len(),
        1,
        "expected 1 workspace-inherited cross-emitter violation, got:\n{}",
        cross_violations.join("\n")
    );
    assert!(
        cross_violations[0].contains("cuda_plugin")
            && cross_violations[0].contains("emitters/faber-emit-cuda/")
    );
}

#[test]
fn resolves_emitter_local_workspace_dependencies_and_fails_closed_when_unresolved() {
    let root = seed_minimal_workspace("nested-emitter-workspace");
    write_file(
        &root,
        "emitters/faber-emit-metal/Cargo.toml",
        "[workspace]\n\
         members = [\".\"]\n\n\
         [workspace.dependencies]\n\
         sibling_cuda = { package = \"faber-emit-cuda\", path = \"../faber-emit-cuda\" }\n\n\
         [package]\n\
         name = \"faber-emit-metal\"\n\n\
         [dependencies]\n\
         radix-kir = { path = \"../../crates/radix-kir\" }\n\
         sibling_cuda = { workspace = true }\n\n\
         [dev-dependencies]\n\
         ghost_dep = { workspace = true }\n",
    );

    let prod_violations = check_emitters_production_deps(&root);
    assert_eq!(
        prod_violations.len(),
        1,
        "expected nested workspace dep to trigger cross-emitter production violation, got:\n{}",
        prod_violations.join("\n")
    );
    assert!(prod_violations[0].contains("emitters/faber-emit-cuda/"));

    let cross_violations = check_cross_emitter_deps(&root);
    assert_eq!(
        cross_violations.len(),
        2,
        "expected nested workspace cross-emitter violation + unresolved ghost_dep violation, got:\n{}",
        cross_violations.join("\n")
    );
    assert!(
        cross_violations
            .iter()
            .any(|v| v.contains("sibling_cuda") && v.contains("emitters/faber-emit-cuda/"))
    );
    assert!(
        cross_violations
            .iter()
            .any(|v| v.contains("ghost_dep") && v.contains("[workspace.dependencies]"))
    );
}

#[test]
fn public_emitters_without_cargo_do_not_require_an_exporter() {
    let root = fixture_workspace("public-faber-emitters");
    write_file(
        &root,
        "emitters/demo/faber.toml",
        "[package]\nname = \"faber-emit-demo\"\n",
    );
    assert!(check_emitters_production_deps(&root).is_empty());

    write_file(
        &root,
        "emitters/demo/Cargo.toml",
        "[package]\nname = \"demo\"\n",
    );
    let violations = check_emitters_production_deps(&root);
    assert!(
        violations.iter().any(|v| v.contains("paths.txt")),
        "{violations:?}"
    );
}
