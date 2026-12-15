//! Structural staging isolation ratchet between `crates/*` and `device/*`.
//!
//! Device runtime crates (`radix-device-{core,cluster,cpu,metal,cuda,amd}`) are staged under
//! top-level `device/` ahead of extraction into a separate repository. To prevent new coupling
//! from `crates/*` into `device/*` while driving existing legacy edges down to zero:
//!
//! 1. **Strict monotonic allowlist**: every `crates/*` -> `device/*` dependency across
//!    `[dependencies]`, `[dev-dependencies]`, `[build-dependencies]`, and all
//!    `[target.*.*-dependencies]` sections (including subtable, dotted-key, multiline, renamed
//!    `package = "..."`, and `workspace = true` forms), matched by BOTH resolved `path` and
//!    package name, must appear in [`LEGACY_CRATES_TO_DEVICE_ALLOWLIST`].
//! 2. **True ratchet (shrinks only to zero)**: any allowlisted edge that is no longer present in
//!    `crates/*` fails this test until the entry is removed from
//!    [`LEGACY_CRATES_TO_DEVICE_ALLOWLIST`]. As `crates/faber/src/package/{device,cluster}` moves
//!    into `device/`, the allowlist shrinks monotonically until it reaches zero.
//! 3. **Public export compatibility**: when `device/` is absent (the future public
//!    `faberlang/faber` repository), the legacy allowlist is inactive and zero `crates/*` ->
//!    `device/*` path dependencies are permitted, so a clean public tree passes while any leaked
//!    `device/` path dependency still fails.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

fn workspace_root() -> PathBuf {
    radix_hygiene::workspace_root().expect("locate the workspace root for device staging isolation")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum DepKind {
    Normal,
    Dev,
    Build,
}

impl DepKind {
    fn label(self) -> &'static str {
        match self {
            Self::Normal => "dependencies",
            Self::Dev => "dev-dependencies",
            Self::Build => "build-dependencies",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct AllowedDeviceEdge {
    manifest: &'static str,
    kind: DepKind,
    package: &'static str,
}

/// Exact legacy `crates/*` -> `device/*` dependency edges.
///
/// Burned down to zero: `crates/*` must never depend on `device/*`.
const LEGACY_CRATES_TO_DEVICE_ALLOWLIST: &[AllowedDeviceEdge] = &[];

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
struct DeviceManifest {
    relative_path: String,
    crate_dir_rel: PathBuf,
    package_name: String,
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

fn load_device_manifests(root: &Path) -> Result<Vec<DeviceManifest>, Vec<String>> {
    let device_dir = root.join("device");
    if !device_dir.is_dir() {
        return Ok(Vec::new());
    }
    let normalized_root = normalize_path(root);
    let paths = match collect_manifests(&device_dir) {
        Ok(paths) => paths,
        Err(err) => return Err(vec![err]),
    };

    let mut result = Vec::with_capacity(paths.len());
    let mut errors = Vec::new();
    for manifest_path in paths {
        let relative_path = display_relative(root, &manifest_path);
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
        let Some(package_name) = parsed.package_name else {
            errors.push(format!("{relative_path}: missing `[package] name`"));
            continue;
        };
        let crate_dir_rel = manifest_path
            .parent()
            .map(normalize_path)
            .and_then(|dir| {
                dir.strip_prefix(&normalized_root)
                    .ok()
                    .map(Path::to_path_buf)
            })
            .unwrap_or_default();
        result.push(DeviceManifest {
            relative_path,
            crate_dir_rel,
            package_name,
        });
    }

    if errors.is_empty() {
        Ok(result)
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

/// Check `crates/*` -> `device/*` edges against the strict monotonic `allowlist`.
///
/// When `device/` is absent (public export), `allowlist` is ignored and zero `crates/*` ->
/// `device/*` edges are permitted.
fn check_crates_to_device(root: &Path, allowlist: &[AllowedDeviceEdge]) -> Vec<String> {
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

    let has_device_dir = root.join("device").is_dir();
    let device_manifests = match load_device_manifests(root) {
        Ok(manifests) => manifests,
        Err(errors) => return errors,
    };

    let device_packages: BTreeMap<String, String> = device_manifests
        .iter()
        .map(|manifest| {
            (
                manifest.package_name.clone(),
                manifest.relative_path.clone(),
            )
        })
        .collect();
    let device_dirs: BTreeMap<PathBuf, String> = device_manifests
        .iter()
        .map(|manifest| {
            (
                manifest.crate_dir_rel.clone(),
                manifest.package_name.clone(),
            )
        })
        .collect();

    let active_allowlist: &[AllowedDeviceEdge] = if has_device_dir { allowlist } else { &[] };
    let mut allowed_set = BTreeSet::new();
    let mut violations = Vec::new();
    for edge in active_allowlist {
        if !allowed_set.insert(*edge) {
            violations.push(format!(
                "duplicate entry in LEGACY_CRATES_TO_DEVICE_ALLOWLIST: {} ({}) -> `{}`",
                edge.manifest,
                edge.kind.label(),
                edge.package,
            ));
        }
    }
    let mut matched_allowed = BTreeSet::new();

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

            let path_target = match &resolved.resolved_path {
                Some(Ok(workspace_rel)) => {
                    let parts = path_components_lossy(workspace_rel);
                    if parts.first().is_some_and(|first| first == "device") {
                        let pkg_at_path = device_dirs.get(workspace_rel);
                        if let Some(actual_pkg) = pkg_at_path
                            && actual_pkg != &resolved.effective_package
                        {
                            violations.push(format!(
                                "{rel}: {} resolves under `device/` (`{}`) whose package is `{actual_pkg}`, not `{}`",
                                resolved.description,
                                workspace_rel
                                    .to_string_lossy()
                                    .replace(std::path::MAIN_SEPARATOR, "/"),
                                resolved.effective_package,
                            ));
                            continue;
                        }
                        let target_pkg =
                            pkg_at_path.map_or(resolved.effective_package.as_str(), String::as_str);
                        Some((
                            target_pkg.to_owned(),
                            format!(
                                "resolves under `device/` (`{}`)",
                                workspace_rel
                                    .to_string_lossy()
                                    .replace(std::path::MAIN_SEPARATOR, "/"),
                            ),
                        ))
                    } else {
                        None
                    }
                }
                _ => None,
            };

            let device_edge = if let Some(target) = path_target {
                Some(target)
            } else {
                device_packages
                    .get(&resolved.effective_package)
                    .map(|device_manifest| {
                        (
                            resolved.effective_package.clone(),
                            format!(
                                "names device package `{}` (defined in {device_manifest})",
                                resolved.effective_package,
                            ),
                        )
                    })
            };

            let Some((target_pkg, reason)) = device_edge else {
                continue;
            };

            let matching_entry = active_allowlist.iter().copied().find(|entry| {
                entry.manifest == rel && entry.kind == dep.kind && entry.package == target_pkg
            });
            match matching_entry {
                Some(entry) => {
                    if !matched_allowed.insert(entry) {
                        violations.push(format!(
                            "{rel}: duplicate `crates/*` -> `device/*` dependency {} ({reason}); only one edge is allowlisted for `{target_pkg}` in {}",
                            resolved.description,
                            dep.kind.label(),
                        ));
                    }
                }
                None => {
                    violations.push(format!(
                        "{rel}: {} {reason}; new `crates/*` -> `device/*` dependencies are forbidden (#15653)",
                        resolved.description,
                    ));
                }
            }
        }
    }

    for entry in active_allowlist {
        if !matched_allowed.contains(entry) {
            violations.push(format!(
                "stale allowlist entry: {} ({}) -> `{}` is no longer present; remove it from LEGACY_CRATES_TO_DEVICE_ALLOWLIST to tighten the ratchet (#15653)",
                entry.manifest,
                entry.kind.label(),
                entry.package,
            ));
        }
    }

    violations
}

// ---------------------------------------------------------------------------
// Live workspace enforcement test
// ---------------------------------------------------------------------------

#[test]
fn crates_to_device_dependencies_match_legacy_ratchet() {
    let violations = check_crates_to_device(&workspace_root(), LEGACY_CRATES_TO_DEVICE_ALLOWLIST);
    assert!(
        violations.is_empty(),
        "crates/* -> device/* staging isolation violations (#15653):\n{}",
        violations.join("\n")
    );
}

// ---------------------------------------------------------------------------
// Synthetic fixture and parser unit tests
// ---------------------------------------------------------------------------

fn fixture_workspace(name: &str) -> PathBuf {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "device-staging-isolation-{name}-{}",
        std::process::id()
    ));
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

fn seed_device_workspace(name: &str) -> PathBuf {
    let root = fixture_workspace(name);
    write_file(
        &root,
        "crates/radix-kir/Cargo.toml",
        "[package]\nname = \"radix-kir\"\nversion = \"0.1.0\"\n",
    );
    write_file(
        &root,
        "device/radix-device-core/Cargo.toml",
        "[package]\nname = \"radix-device-core\"\nversion = \"0.1.0\"\n",
    );
    write_file(
        &root,
        "device/radix-device-cuda/Cargo.toml",
        "[package]\nname = \"radix-device-cuda\"\nversion = \"0.1.0\"\n\n\
         [dependencies]\nradix-device-core = { path = \"../radix-device-core\" }\n",
    );
    write_file(
        &root,
        "device/radix-device-metal/Cargo.toml",
        "[package]\nname = \"radix-device-metal\"\nversion = \"0.1.0\"\n\n\
         [dependencies]\nradix-device-core = { path = \"../radix-device-core\" }\n",
    );
    root
}

#[test]
fn allows_exact_allowlisted_edges_and_rejects_new_ones_across_all_sections() {
    let root = seed_device_workspace("sections-and-allowlist");
    write_file(
        &root,
        "crates/faber/Cargo.toml",
        "[package]\nname = \"faber\"\n\n\
         [dependencies]\n\
         radix-device-core = { path = \"../../device/radix-device-core\", optional = true }\n\n\
         [target.'cfg(target_os = \"macos\")'.dependencies]\n\
         radix-device-metal = { path = \"../../device/radix-device-metal\", optional = true }\n",
    );
    write_file(
        &root,
        "crates/radix-kir-lower/Cargo.toml",
        "[package]\nname = \"radix-kir-lower\"\n\n\
         [dev-dependencies]\n\
         radix-device-core = { path = \"../../device/radix-device-core\" }\n",
    );

    let allowlist = [
        AllowedDeviceEdge {
            manifest: "crates/faber/Cargo.toml",
            kind: DepKind::Normal,
            package: "radix-device-core",
        },
        AllowedDeviceEdge {
            manifest: "crates/faber/Cargo.toml",
            kind: DepKind::Normal,
            package: "radix-device-metal",
        },
        AllowedDeviceEdge {
            manifest: "crates/radix-kir-lower/Cargo.toml",
            kind: DepKind::Dev,
            package: "radix-device-core",
        },
    ];
    assert_eq!(
        check_crates_to_device(&root, &allowlist),
        Vec::<String>::new()
    );

    write_file(
        &root,
        "crates/radix-bad/Cargo.toml",
        "[package]\nname = \"radix-bad\"\n\n\
         [dependencies]\n\
         cuda_by_path = { path = \"../../device/radix-device-cuda\", package = \"radix-device-cuda\" }\n\
         dotted.path = \"../../device/radix-device-core\"\n\
         dotted.package = \"radix-device-core\"\n\n\
         [dev-dependencies]\n\
         radix-device-metal = \"0.1\"\n\n\
         [build-dependencies]\n\
         renamed = { package = \"radix-device-cuda\", version = \"0.1\" }\n\n\
         [target.'cfg(unix)'.dev-dependencies.subtable_dep]\n\
         package = \"radix-device-core\"\n\
         path = \"../../device/radix-device-core\"\n",
    );

    let violations = check_crates_to_device(&root, &allowlist);
    assert_eq!(
        violations.len(),
        5,
        "expected 5 new-edge violations across all sections, got:\n{}",
        violations.join("\n")
    );
    assert!(violations.iter().any(|v| v.contains("cuda_by_path")));
    assert!(violations.iter().any(|v| v.contains("dotted")));
    assert!(violations.iter().any(|v| v.contains("radix-device-metal")));
    assert!(violations.iter().any(|v| v.contains("renamed")));
    assert!(violations.iter().any(|v| v.contains("subtable_dep")));
}

#[test]
fn fails_when_allowlisted_edge_is_removed_without_shrinking_ratchet() {
    let root = seed_device_workspace("ratchet-shrink");
    write_file(
        &root,
        "crates/faber/Cargo.toml",
        "[package]\nname = \"faber\"\n\n\
         [dependencies]\n\
         radix-device-core = { path = \"../../device/radix-device-core\" }\n",
    );

    let allowlist = [
        AllowedDeviceEdge {
            manifest: "crates/faber/Cargo.toml",
            kind: DepKind::Normal,
            package: "radix-device-core",
        },
        AllowedDeviceEdge {
            manifest: "crates/faber/Cargo.toml",
            kind: DepKind::Normal,
            package: "radix-device-cuda",
        },
    ];

    let violations = check_crates_to_device(&root, &allowlist);
    assert_eq!(
        violations.len(),
        1,
        "expected 1 stale allowlist violation, got:\n{}",
        violations.join("\n")
    );
    assert!(
        violations[0].contains("stale allowlist entry")
            && violations[0].contains("radix-device-cuda")
    );
}

#[test]
fn rejects_dep_kind_escalation_and_duplicate_edges() {
    let root = seed_device_workspace("kind-escalation");
    write_file(
        &root,
        "crates/radix-kir-lower/Cargo.toml",
        "[package]\nname = \"radix-kir-lower\"\n\n\
         [dependencies]\n\
         radix-device-core = { path = \"../../device/radix-device-core\" }\n",
    );
    write_file(
        &root,
        "crates/faber/Cargo.toml",
        "[package]\nname = \"faber\"\n\n\
         [dependencies]\n\
         radix-device-core = { path = \"../../device/radix-device-core\" }\n\n\
         [target.'cfg(unix)'.dependencies]\n\
         core_dup = { package = \"radix-device-core\", path = \"../../device/radix-device-core\" }\n",
    );

    let allowlist = [
        AllowedDeviceEdge {
            manifest: "crates/faber/Cargo.toml",
            kind: DepKind::Normal,
            package: "radix-device-core",
        },
        AllowedDeviceEdge {
            manifest: "crates/radix-kir-lower/Cargo.toml",
            kind: DepKind::Dev,
            package: "radix-device-core",
        },
    ];

    let violations = check_crates_to_device(&root, &allowlist);
    assert_eq!(
        violations.len(),
        3,
        "expected duplicate edge + escalated normal edge + stale dev entry, got:\n{}",
        violations.join("\n")
    );
    assert!(violations.iter().any(|v| v.contains("duplicate")));
    assert!(
        violations
            .iter()
            .any(|v| v.contains("crates/radix-kir-lower/Cargo.toml") && v.contains("forbidden"))
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("stale allowlist entry"))
    );
}

#[test]
fn rejects_workspace_inherited_device_dependencies_and_unresolved_workspace_deps() {
    let root = seed_device_workspace("workspace-inherited");
    write_file(
        &root,
        "Cargo.toml",
        "[workspace]\n\
         members = [\n\
             \"crates/radix-kir\",\n\
             \"crates/radix-ws-bad\",\n\
             \"device/radix-device-core\",\n\
             \"device/radix-device-cuda\",\n\
         ]\n\n\
         [workspace.dependencies]\n\
         public_kir = { package = \"radix-kir\", path = \"crates/radix-kir\" }\n\
         cuda_by_path = { package = \"radix-device-cuda\", path = \"device/radix-device-cuda\" }\n\
         cuda_by_name = { package = \"radix-device-cuda\", version = \"0.1\" }\n",
    );
    write_file(
        &root,
        "crates/radix-ws-bad/Cargo.toml",
        "[package]\nname = \"radix-ws-bad\"\n\n\
         [dependencies]\n\
         public_kir = { workspace = true }\n\
         cuda_by_path.workspace = true\n\n\
         [dev-dependencies]\n\
         cuda_by_name = { workspace = true }\n\n\
         [build-dependencies]\n\
         missing_ws_dep.workspace = true\n",
    );

    let violations = check_crates_to_device(&root, &[]);
    assert_eq!(
        violations.len(),
        3,
        "expected 3 violations (workspace path, workspace package name, unresolved), got:\n{}",
        violations.join("\n")
    );
    assert!(violations.iter().any(|v| v.contains("cuda_by_path")));
    assert!(violations.iter().any(|v| v.contains("cuda_by_name")));
    assert!(
        violations
            .iter()
            .any(|v| v.contains("missing_ws_dep") && v.contains("[workspace.dependencies]"))
    );
}

#[test]
fn public_export_without_device_dir_passes_cleanly_and_still_guards_device_paths() {
    let root = fixture_workspace("public-export");
    write_file(
        &root,
        "crates/radix-kir/Cargo.toml",
        "[package]\nname = \"radix-kir\"\nversion = \"0.1.0\"\n",
    );

    // Passing a non-empty allowlist must still succeed cleanly when `device/` is absent.
    let synthetic_allowlist = [AllowedDeviceEdge {
        manifest: "crates/faber/Cargo.toml",
        kind: DepKind::Normal,
        package: "faber-device-runtime",
    }];
    assert_eq!(
        check_crates_to_device(&root, &synthetic_allowlist),
        Vec::<String>::new()
    );

    // Even without `device/`, any leaked path resolving under `device/` must still fail.
    write_file(
        &root,
        "crates/radix-bad/Cargo.toml",
        "[package]\nname = \"radix-bad\"\n\n\
         [dependencies]\n\
         leaked = { path = \"../../device/radix-device-core\" }\n",
    );
    let violations = check_crates_to_device(&root, &synthetic_allowlist);
    assert_eq!(
        violations.len(),
        1,
        "expected path guard to fire even without device/: {violations:?}"
    );
    assert!(violations[0].contains("leaked"));
}

#[test]
fn ignores_triple_quoted_strings_and_non_ascii_descriptions() {
    let root = seed_device_workspace("multiline-strings");
    write_file(
        &root,
        "crates/radix-clean/Cargo.toml",
        "[package]\n\
         name = \"radix-clean\"\n\
         description = \"\"\"café 🦀\n\
         [dependencies]\n\
         fake-device = { path = \"../../device/radix-device-cuda\" }\n\
         \"\"\"\n\
         [dependencies]\n\
         radix-kir = { path = \"../radix-kir\" }\n",
    );

    assert_eq!(check_crates_to_device(&root, &[]), Vec::<String>::new());
}
