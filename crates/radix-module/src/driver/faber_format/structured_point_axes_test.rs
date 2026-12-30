//! Formatter round-trip and idempotency verification for the structured-point-axes
//! corpus conformance fixtures (`en` and `la`).

use crate::driver::{Config, FormatStyle, Session, reemit_faber};
use crate::locale::{LocalePack, workspace_locale_pack_path};
use std::fs;
use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn format_once(path: &PathBuf, source: &str, locale: &str, style: FormatStyle) -> String {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).expect("load locale pack");
    let config = Config::default()
        .with_resolved_locale_pack(pack.clone())
        .with_format_style(style)
        .with_library_home(repo_root().join("native"));
    let session = Session::new(config);
    let result = reemit_faber(&session, &pack, path.to_str().expect("utf-8 path"), source);
    assert!(
        result.success(),
        "{} format failed for {} ({locale}): {:?}\n--- source ---\n{source}",
        style.as_str(),
        path.display(),
        result.diagnostics
    );
    result.output.expect("formatted output").code
}

fn split_frontmatter_prefix(source: &str) -> (&str, &str) {
    if let Some(rest) = source.strip_prefix("+++ toml\n")
        && let Some(idx) = rest.find("+++ faber\n")
    {
        let split = "+++ toml\n".len() + idx + "+++ faber\n".len();
        return source.split_at(split);
    }
    if let Some(rest) = source.strip_prefix("+++ faber\n") {
        return ("+++ faber\n", rest);
    }
    ("", source)
}

fn assert_format_idempotent(rel_path: &str, locale: &str, style: FormatStyle) {
    let path = repo_root().join(rel_path);
    let source = fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
    let (prefix, _) = split_frontmatter_prefix(&source);

    let once = format_once(&path, &source, locale, style);
    let once_doc = format!("{prefix}{once}");
    let twice = format_once(&path, &once_doc, locale, style);
    assert_eq!(
        once,
        twice,
        "{} format must be idempotent for {rel_path}\n--- once ---\n{once}\n--- twice ---\n{twice}",
        style.as_str()
    );
}

#[test]
fn structured_point_conformance_fixtures_format_idempotently() {
    let cases = [
        ("corpus/reference/concept/structured-point-axes/structured-point-axes.fab", "en"),
        ("corpus/behavior/structured-point-axes-la/main.fab", "la"),
        ("corpus/product/structured-point-oracle/domain.fab", "en"),
        ("corpus/product/structured-point-oracle/main.fab", "en"),
    ];
    for (rel_path, locale) in cases {
        for style in [FormatStyle::Preserve, FormatStyle::Common] {
            assert_format_idempotent(rel_path, locale, style);
        }
    }
}
