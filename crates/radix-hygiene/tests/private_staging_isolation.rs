//! Structural isolation invariant between `crates/*` and `private/*`.
//!
//! Enforces the cutover staging rule: everything under `crates/` is
//! destined for the public `faberlang/faber` repository, while private
//! harnesses, oracles, and retiring tools live under `private/`. Therefore:
//!
//! 1. **Zero `crates/*` -> `private/*` Cargo dependencies** across
//!    `[dependencies]`, `[dev-dependencies]`, `[build-dependencies]`, and all
//!    `[target.*.*-dependencies]` sections, checked by both resolved `path`
//!    and package name.
//! 2. **Zero `crates/*` -> `private/*` Rust source path escapes** via
//!    `#[path = "..."]` or `include_str!("...")` / `include_bytes!("...")` /
//!    `include!("...")`.
//!
//! When running in the public exported repository where `private/` is absent,
//! path-based `crates/*` -> `private/*` guards still run while package-name
//! discovery under `private/` returns cleanly.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

fn workspace_root() -> PathBuf {
    radix_hygiene::workspace_root()
        .expect("locate the workspace root for private staging isolation")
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
                } else {
                    normalized.push(component.as_os_str());
                }
            }
        }
    }
    normalized
}

fn collect_files(
    dir: &Path,
    file_name: Option<&str>,
    extension: Option<&str>,
) -> Result<Vec<PathBuf>, String> {
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    collect_files_rec(dir, file_name, extension, &mut out)?;
    out.sort();
    Ok(out)
}

fn collect_files_rec(
    dir: &Path,
    file_name: Option<&str>,
    extension: Option<&str>,
    out: &mut Vec<PathBuf>,
) -> Result<(), String> {
    let entries = fs::read_dir(dir).map_err(|err| format!("read {}: {err}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|err| format!("read entry in {}: {err}", dir.display()))?;
        let path = entry.path();
        let file_type = entry
            .file_type()
            .map_err(|err| format!("stat {}: {err}", path.display()))?;
        if file_type.is_symlink() {
            continue;
        }
        if file_type.is_dir() {
            if matches!(
                path.file_name().and_then(|n| n.to_str()),
                Some("target" | ".git")
            ) {
                continue;
            }
            collect_files_rec(&path, file_name, extension, out)?;
        } else if file_type.is_file() {
            let matches_name = file_name
                .is_none_or(|want| path.file_name().and_then(|n| n.to_str()) == Some(want));
            let matches_ext = extension
                .is_none_or(|want| path.extension().and_then(|e| e.to_str()) == Some(want));
            if matches_name && matches_ext {
                out.push(path);
            }
        }
    }
    Ok(())
}

#[derive(Debug, Default)]
struct ManifestDeps {
    package_name: Option<String>,
    deps: Vec<DepEntry>,
}

#[derive(Debug)]
struct DepEntry {
    section: String,
    key: String,
    package: Option<String>,
    path: Option<String>,
}

impl DepEntry {
    fn effective_package(&self) -> &str {
        self.package.as_deref().unwrap_or(&self.key)
    }
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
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
            return &line[..idx];
        }
    }
    line
}

fn parse_quoted_string(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if let Some(inner) = trimmed.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        return Some(inner.to_owned());
    }
    if let Some(inner) = trimmed
        .strip_prefix('\'')
        .and_then(|s| s.strip_suffix('\''))
    {
        return Some(inner.to_owned());
    }
    None
}

fn extract_inline_field(table: &str, field: &str) -> Option<String> {
    let inner = table.trim().strip_prefix('{')?.strip_suffix('}')?;
    for part in split_top_level_commas(inner) {
        let Some((lhs, rhs)) = part.split_once('=') else {
            continue;
        };
        if lhs.trim().trim_matches('"').trim_matches('\'') == field {
            return parse_quoted_string(rhs);
        }
    }
    None
}

fn split_top_level_commas(input: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0;
    let mut depth = 0usize;
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, ch) in input.char_indices() {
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
                '{' | '[' => depth += 1,
                '}' | ']' => depth = depth.saturating_sub(1),
                ',' if depth == 0 => {
                    parts.push(&input[start..idx]);
                    start = idx + 1;
                }
                _ => {}
            }
        }
    }
    parts.push(&input[start..]);
    parts
}

fn split_dotted_key(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_double = false;
    let mut in_single = false;
    for ch in raw.chars() {
        if in_double {
            if ch == '"' {
                in_double = false;
            } else {
                cur.push(ch);
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                cur.push(ch);
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '.' => {
                    let trimmed = cur.trim();
                    if !trimmed.is_empty() {
                        out.push(trimmed.to_owned());
                    }
                    cur.clear();
                }
                _ => cur.push(ch),
            }
        }
    }
    let trimmed = cur.trim();
    if !trimmed.is_empty() {
        out.push(trimmed.to_owned());
    }
    out
}

fn is_dep_table_name(name: &str) -> bool {
    matches!(
        name,
        "dependencies" | "dev-dependencies" | "build-dependencies"
    )
}

#[derive(Debug, Clone)]
enum Section {
    Package,
    Deps(String),
    DepSubtable(String, String),
    Other,
}

fn classify_header(header: &str) -> Section {
    let parts = split_dotted_key(header);
    let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
    match refs.as_slice() {
        ["package"] => Section::Package,
        ["workspace", "dependencies"] => Section::Deps("[workspace.dependencies]".to_owned()),
        ["workspace", "dependencies", key] => {
            Section::DepSubtable("[workspace.dependencies]".to_owned(), (*key).to_owned())
        }
        ["patch", registry] => Section::Deps(format!("[patch.{registry}]")),
        ["patch", registry, key] => {
            Section::DepSubtable(format!("[patch.{registry}]"), (*key).to_owned())
        }
        [table] if is_dep_table_name(table) => Section::Deps(format!("[{table}]")),
        [table, key] if is_dep_table_name(table) => {
            Section::DepSubtable(format!("[{table}]"), (*key).to_owned())
        }
        ["target", cfg, table] if is_dep_table_name(table) => {
            Section::Deps(format!("[target.'{cfg}'.{table}]"))
        }
        ["target", cfg, table, key] if is_dep_table_name(table) => {
            Section::DepSubtable(format!("[target.'{cfg}'.{table}]"), (*key).to_owned())
        }
        _ => Section::Other,
    }
}

// Ignore delimiters inside strings and nested arrays/tables when joining an inline table.
fn inline_table_closed(input: &str) -> bool {
    let Some((_, rhs)) = input.split_once('=') else {
        return true;
    };
    let mut depth = 0usize;
    let mut quote = None;
    let mut escaped = false;
    for ch in rhs.chars() {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if q == '"' && ch == '\\' {
                escaped = true;
            } else if ch == q {
                quote = None;
            }
        } else {
            match ch {
                '"' | '\'' => quote = Some(ch),
                '{' | '[' => depth += 1,
                '}' | ']' => depth = depth.saturating_sub(1),
                _ => {}
            }
        }
    }
    depth == 0
}

fn parse_manifest_deps(text: &str) -> ManifestDeps {
    let mut parsed = ManifestDeps::default();
    let mut section = Section::Other;
    let mut index: BTreeMap<(String, String), usize> = BTreeMap::new();

    let mut lines = text.lines();
    while let Some(raw_line) = lines.next() {
        let mut joined = strip_toml_comment(raw_line).to_owned();
        if joined
            .split_once('=')
            .is_some_and(|(_, rhs)| rhs.trim_start().starts_with('{'))
        {
            while !inline_table_closed(&joined) {
                let Some(next) = lines.next() else { break };
                joined.push(' ');
                joined.push_str(strip_toml_comment(next));
            }
        }
        let line = joined.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') && !line.starts_with("[[") {
            section = classify_header(&line[1..line.len() - 1]);
            continue;
        }
        let Some((lhs, rhs)) = line.split_once('=') else {
            continue;
        };
        let keys = split_dotted_key(lhs);
        let key_refs: Vec<&str> = keys.iter().map(String::as_str).collect();

        match &section {
            Section::Package => {
                if key_refs.as_slice() == ["name"]
                    && let Some(name) = parse_quoted_string(rhs)
                {
                    parsed.package_name = Some(name);
                }
            }
            Section::Deps(sec_name) => match key_refs.as_slice() {
                [dep_key] => {
                    let pos = upsert_dep(&mut parsed.deps, &mut index, sec_name, dep_key);
                    if let Some(pkg) = extract_inline_field(rhs, "package") {
                        parsed.deps[pos].package = Some(pkg);
                    }
                    if let Some(path) = extract_inline_field(rhs, "path") {
                        parsed.deps[pos].path = Some(path);
                    }
                }
                [dep_key, field] => {
                    let pos = upsert_dep(&mut parsed.deps, &mut index, sec_name, dep_key);
                    apply_dep_field(&mut parsed.deps[pos], field, rhs);
                }
                _ => {}
            },
            Section::DepSubtable(sec_name, dep_key) => {
                if let [field] = key_refs.as_slice() {
                    let pos = upsert_dep(&mut parsed.deps, &mut index, sec_name, dep_key);
                    apply_dep_field(&mut parsed.deps[pos], field, rhs);
                }
            }
            Section::Other => {}
        }
    }

    parsed
}

fn upsert_dep(
    deps: &mut Vec<DepEntry>,
    index: &mut BTreeMap<(String, String), usize>,
    section: &str,
    key: &str,
) -> usize {
    let map_key = (section.to_owned(), key.to_owned());
    if let Some(&pos) = index.get(&map_key) {
        return pos;
    }
    let pos = deps.len();
    deps.push(DepEntry {
        section: section.to_owned(),
        key: key.to_owned(),
        package: None,
        path: None,
    });
    index.insert(map_key, pos);
    pos
}

fn apply_dep_field(entry: &mut DepEntry, field: &str, rhs: &str) {
    match field {
        "package" => {
            if let Some(pkg) = parse_quoted_string(rhs) {
                entry.package = Some(pkg);
            }
        }
        "path" => {
            if let Some(path) = parse_quoted_string(rhs) {
                entry.path = Some(path);
            }
        }
        _ => {}
    }
}

fn resolves_into_private(normalized_root: &Path, from_file: &Path, raw_rel: &str) -> bool {
    let Some(parent) = from_file.parent() else {
        return false;
    };
    let resolved = normalize_path(&parent.join(raw_rel));
    let Ok(rel) = resolved.strip_prefix(normalized_root) else {
        return false;
    };
    matches!(
        rel.components().next(),
        Some(Component::Normal(first)) if first == "private"
    )
}

fn check_private_staging_isolation(root: &Path) -> Result<Vec<String>, String> {
    let normalized_root = normalize_path(root);
    let mut violations = Vec::new();

    // Discover package names under `private/` (empty in exported public trees).
    let mut private_packages: BTreeSet<String> = BTreeSet::new();
    for manifest in collect_files(&root.join("private"), Some("Cargo.toml"), None)? {
        let text = fs::read_to_string(&manifest)
            .map_err(|err| format!("read {}: {err}", display_relative(root, &manifest)))?;
        let parsed = parse_manifest_deps(&text);
        if let Some(name) = parsed.package_name {
            private_packages.insert(name);
        }
    }

    // 1. Zero `crates/*` -> `private/*` Cargo dependencies (by path or package name).
    let mut manifests = collect_files(&root.join("crates"), Some("Cargo.toml"), None)?;
    if root.join("Cargo.toml").is_file() {
        manifests.push(root.join("Cargo.toml"));
    }
    for manifest in manifests {
        let rel = display_relative(root, &manifest);
        let text = fs::read_to_string(&manifest).map_err(|err| format!("read {rel}: {err}"))?;
        let parsed = parse_manifest_deps(&text);
        for dep in &parsed.deps {
            let path_hits_private = dep
                .path
                .as_deref()
                .is_some_and(|p| resolves_into_private(&normalized_root, &manifest, p));
            let pkg_hits_private = private_packages.contains(dep.effective_package());
            if path_hits_private || pkg_hits_private {
                violations.push(format!(
                    "{rel}: forbidden dependency on private staging crate via {} `{}` (package `{}`, path = {:?})",
                    dep.section,
                    dep.key,
                    dep.effective_package(),
                    dep.path
                ));
            }
        }
    }

    // 2. Zero `crates/*` -> `private/*` Rust source includes (`#[path = ...]`, `include_*!`).
    let needles = ["include_str!(\"", "include_bytes!(\"", "include!(\""];
    for rs_file in collect_files(&root.join("crates"), None, Some("rs"))? {
        let rel = display_relative(root, &rs_file);
        if rel == "crates/radix-hygiene/tests/private_staging_isolation.rs" {
            continue;
        }
        let text = fs::read_to_string(&rs_file).map_err(|err| format!("read {rel}: {err}"))?;
        for (line_idx, line) in text.lines().enumerate() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("//") {
                continue;
            }
            // Rust permits whitespace around the attribute name and equals sign.
            for after in line.match_indices("#[").filter_map(|(i, _)| {
                let rest = line[i + 2..]
                    .trim_start()
                    .strip_prefix("path")?
                    .trim_start();
                rest.strip_prefix('=')?.trim_start().strip_prefix('"')
            }) {
                if let Some((raw_path, _)) = after.split_once('"')
                    && resolves_into_private(&normalized_root, &rs_file, raw_path)
                {
                    violations.push(format!(
                        "{rel}:{}: forbidden source reference into private/: `{raw_path}`",
                        line_idx + 1
                    ));
                }
            }
            for needle in needles {
                if let Some(after) = line.split_once(needle).map(|(_, rest)| rest)
                    && let Some((raw_path, _)) = after.split_once('"')
                    && resolves_into_private(&normalized_root, &rs_file, raw_path)
                {
                    violations.push(format!(
                        "{rel}:{}: forbidden source reference into private/: `{raw_path}`",
                        line_idx + 1
                    ));
                }
            }
        }
    }

    Ok(violations)
}

#[test]
fn crates_do_not_depend_on_private_staging() {
    let root = workspace_root();
    let violations = check_private_staging_isolation(&root)
        .expect("check private staging isolation across workspace");
    assert!(
        violations.is_empty(),
        "crates/* must never depend on private/* (#15653):\n{}",
        violations.join("\n")
    );
}

#[test]
fn detects_path_and_package_dependencies_into_private_staging() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("private-staging-isolation-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("private/secret-tool/src")).expect("create private fixture");
    fs::create_dir_all(dir.join("crates/public-lib/src")).expect("create public fixture");

    fs::write(
        dir.join("private/secret-tool/Cargo.toml"),
        "[package]\nname = \"secret-tool\"\nversion = \"0.1.0\"\n",
    )
    .expect("write private manifest");
    fs::write(
        dir.join("crates/public-lib/Cargo.toml"),
        "[package]\nname = \"public-lib\"\nversion = \"0.1.0\"\n\n\
         [dev-dependencies]\n\
         secret-tool = { path = \"../../private/secret-tool\" }\n\
         [target.'cfg(unix)'.dependencies]\n\
         alias = { package = \"secret-tool\", version = \"0.1.0\" }\n",
    )
    .expect("write public manifest");
    fs::write(
        dir.join("crates/public-lib/src/lib.rs"),
        "#[path = \"../../../private/secret-tool/src/lib.rs\"]\nmod leaked;\n",
    )
    .expect("write public source");

    let violations = check_private_staging_isolation(&dir).expect("run fixture check");
    assert_eq!(violations.len(), 3, "violations: {violations:#?}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn detects_multiline_workspace_patch_and_path_spacing() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "private-staging-isolation-variants-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("crates/public/src")).unwrap();
    fs::create_dir_all(dir.join("private/secret")).unwrap();
    fs::write(
        dir.join("private/secret/Cargo.toml"),
        "[package]\nname = \"secret\"\n",
    )
    .unwrap();
    fs::write(
        dir.join("Cargo.toml"),
        r#"
[workspace.dependencies]
inherited = { path = "private/secret" }
[patch.crates-io]
patched = { package = "secret", version = "1" }
"#,
    )
    .unwrap();
    fs::write(
        dir.join("crates/public/Cargo.toml"),
        r#"
[dependencies]
inherited.workspace = true
multiline = { features = ["a,b"], # continuation
    path = "../../private/secret",
}
"#,
    )
    .unwrap();
    fs::write(dir.join("crates/public/src/lib.rs"), "#[path=\"../../../private/secret/lib.rs\"]\nmod a;\n#[ path  =  \"../../../private/secret/lib.rs\"]\nmod b;\n").unwrap();
    let violations = check_private_staging_isolation(&dir).unwrap();
    for expected in [
        "[workspace.dependencies] `inherited`",
        "[patch.crates-io] `patched`",
        "[dependencies] `multiline`",
        "lib.rs:1:",
        "lib.rs:3:",
    ] {
        assert!(
            violations.iter().any(|v| v.contains(expected)),
            "missing {expected}: {violations:#?}"
        );
    }
    assert_eq!(violations.len(), 5, "{violations:#?}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn absent_private_dir_passes_cleanly_for_public_trees() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "private-staging-isolation-public-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("crates/public-lib/src")).expect("create public fixture");
    fs::write(
        dir.join("crates/public-lib/Cargo.toml"),
        "[package]\nname = \"public-lib\"\nversion = \"0.1.0\"\n",
    )
    .expect("write public manifest");
    fs::write(dir.join("crates/public-lib/src/lib.rs"), "pub fn ok() {}\n")
        .expect("write public source");

    let violations = check_private_staging_isolation(&dir).expect("run public-tree check");
    assert!(violations.is_empty(), "violations: {violations:#?}");
    let _ = fs::remove_dir_all(&dir);
}
