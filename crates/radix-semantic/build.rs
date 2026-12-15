//! Validate `locale/registry.toml` at compile time and emit static registry metadata.
//!
//! Keeping validation in `build.rs` ensures an invalid registry fails the build
//! immediately rather than falling back to an empty list at runtime, while keeping
//! `radix-semantic` library code free of filesystem I/O.

use std::collections::BTreeSet;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

#[derive(Default)]
struct RawEntry {
    id: Option<String>,
    role: Option<String>,
    detectable: Option<bool>,
    render_ebnf: Option<bool>,
}

fn parse_bool(value: &str, line_no: usize) -> bool {
    match value {
        "true" => true,
        "false" => false,
        other => panic!("locale/registry.toml:{line_no}: expected boolean, got {other:?}"),
    }
}

fn parse_quoted(value: &str, line_no: usize) -> String {
    let trimmed = value.trim();
    assert!(
        trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"'),
        "locale/registry.toml:{line_no}: expected quoted string, got {value:?}"
    );
    trimmed[1..trimmed.len() - 1].to_owned()
}

fn finish_entry(
    raw: RawEntry,
    seen: &mut BTreeSet<String>,
    out: &mut Vec<(String, &'static str, bool, bool)>,
) {
    let id = raw
        .id
        .expect("locale/registry.toml: [[locales]] missing `id`");
    assert!(
        !id.trim().is_empty(),
        "locale/registry.toml: [[locales]] has empty `id`"
    );
    assert!(
        seen.insert(id.clone()),
        "locale/registry.toml: duplicate locale id {id:?}"
    );
    let role = match raw
        .role
        .expect("locale/registry.toml: [[locales]] missing `role`")
        .as_str()
    {
        "core" => "LocaleRole::Core",
        "translated" => "LocaleRole::Translated",
        other => panic!("locale/registry.toml: unknown role {other:?} for {id:?}"),
    };
    let detectable = raw
        .detectable
        .expect("locale/registry.toml: [[locales]] missing `detectable`");
    let render_ebnf = raw
        .render_ebnf
        .expect("locale/registry.toml: [[locales]] missing `render_ebnf`");
    out.push((id, role, detectable, render_ebnf));
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let registry_path = manifest_dir.join("../../locale/registry.toml");
    println!("cargo:rerun-if-changed={}", registry_path.display());

    let source = fs::read_to_string(&registry_path)
        .unwrap_or_else(|err| panic!("read {}: {err}", registry_path.display()));

    let mut schema_version: Option<u32> = None;
    let mut current: Option<RawEntry> = None;
    let mut seen = BTreeSet::new();
    let mut entries = Vec::new();

    for (idx, raw_line) in source.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line == "[[locales]]" {
            if let Some(entry) = current.take() {
                finish_entry(entry, &mut seen, &mut entries);
            }
            current = Some(RawEntry::default());
            continue;
        }
        let (key, value) = line.split_once('=').unwrap_or_else(|| {
            panic!("locale/registry.toml:{line_no}: expected `key = value`, got {line:?}")
        });
        let key = key.trim();
        let value = value.trim();
        if let Some(entry) = current.as_mut() {
            match key {
                "id" => entry.id = Some(parse_quoted(value, line_no)),
                "role" => entry.role = Some(parse_quoted(value, line_no)),
                "detectable" => entry.detectable = Some(parse_bool(value, line_no)),
                "render_ebnf" => entry.render_ebnf = Some(parse_bool(value, line_no)),
                other => {
                    panic!("locale/registry.toml:{line_no}: unknown [[locales]] key {other:?}")
                }
            }
        } else {
            match key {
                "schema_version" => {
                    let parsed: u32 = value.parse().unwrap_or_else(|err| {
                        panic!("locale/registry.toml:{line_no}: invalid schema_version {value:?}: {err}")
                    });
                    schema_version = Some(parsed);
                }
                other => panic!("locale/registry.toml:{line_no}: unknown top-level key {other:?}"),
            }
        }
    }
    if let Some(entry) = current.take() {
        finish_entry(entry, &mut seen, &mut entries);
    }

    assert_eq!(
        schema_version,
        Some(1),
        "locale/registry.toml: unsupported schema_version {schema_version:?} (expected 1)"
    );
    assert!(
        !entries.is_empty(),
        "locale/registry.toml: declares no locales"
    );

    let mut generated = String::from(
        "/// Build-time-validated entries from `locale/registry.toml`.\n\
         pub const INSTALLED_LOCALE_SPECS: &[InstalledLocaleSpec] = &[\n",
    );
    for (id, role, detectable, render_ebnf) in &entries {
        writeln!(
            generated,
            "    InstalledLocaleSpec {{ id: {id:?}, role: {role}, detectable: {detectable}, render_ebnf: {render_ebnf} }},"
        )
        .expect("write to String");
    }
    generated.push_str("];\n");

    let dest = out_dir.join("installed_locale_registry.rs");
    fs::write(&dest, generated).unwrap_or_else(|err| panic!("write {}: {err}", dest.display()));
}
