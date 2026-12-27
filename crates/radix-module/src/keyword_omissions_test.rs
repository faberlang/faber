use std::collections::BTreeMap;
use std::path::PathBuf;

/// Reader-pack keyword rows that installed packs intentionally omit.
///
/// The single source is `locale/pack-parity-baseline.toml` `[intended_omissions]`,
/// which `scripta/check-locale-pack-parity` reads too, so the static gate and this
/// completeness rule cannot drift. The entries are settled per-locale exceptions
/// (retired range words, the `conversion` registry alias, la `responsum`); the
/// reasons live in that file's header, and no pack row is synthesized here.
#[derive(serde::Deserialize)]
struct IntendedOmissionsFile {
    intended_omissions: BTreeMap<String, OmittedKeywordRows>,
}

#[derive(serde::Deserialize)]
struct OmittedKeywordRows {
    #[serde(default)]
    keywords: Vec<String>,
}

fn parity_baseline_path() -> PathBuf {
    // `workspace_locale_pack_path("la")` is `<locale root>/la/pack.toml`.
    crate::locale::workspace_locale_pack_path("la")
        .parent()
        .and_then(std::path::Path::parent)
        .map(|locale_root| locale_root.join("pack-parity-baseline.toml"))
        .expect("installed la pack path should name a locale directory")
}

fn read_intended_omissions(path: &std::path::Path) -> Vec<(String, String)> {
    let source = std::fs::read_to_string(path).unwrap_or_else(|err| panic!("read {}: {err:?}", path.display()));
    let parsed: IntendedOmissionsFile =
        toml::from_str(&source).unwrap_or_else(|err| panic!("parse {}: {err:?}", path.display()));
    parsed
        .intended_omissions
        .into_iter()
        .flat_map(|(locale, rows)| {
            rows.keywords
                .into_iter()
                .map(move |key| (locale.clone(), key))
        })
        .collect()
}

pub(super) fn sealed_keyword_row_omissions() -> &'static [(String, String)] {
    static OMISSIONS: std::sync::OnceLock<Vec<(String, String)>> = std::sync::OnceLock::new();
    OMISSIONS.get_or_init(|| read_intended_omissions(&parity_baseline_path()))
}

/// Installed packs own the batch modifier spelling as part of the sealed keyword surface.
pub(super) fn is_allowed_keyword_row_omission(pack_id: &str, section: &str, key: &str) -> bool {
    section == "keyword"
        && sealed_keyword_row_omissions()
            .iter()
            .any(|(omitted_locale, omitted_key)| omitted_locale == pack_id && omitted_key == key)
}
