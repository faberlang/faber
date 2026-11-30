//! The corpus/reference bounded-value exemplars and the semantic layer agree.
//!
//! Walking every `corpus/reference/**/*.fab` case through the production
//! analysis entry point proves two invariants of the bounded explicit-value
//! ruling that the per-fixture tests cannot: no accept case acquires a bounded
//! value from a named place or captures one in a closure, and every reject case
//! that names a bounded acquisition diagnostic produces exactly that issue.
//! Unlike the corpus runner this harness resolves no imports and selects no
//! device. Unrelated cases that do not analyze standalone are not judged;
//! bounded exemplars must parse and lower successfully.

use crate::locale::{LocalePack, workspace_locale_pack_path};
use crate::test_support::{analyze_source_with_config, issue};
use radix_target::Target;
use std::fs;
use std::path::{Path, PathBuf};

const NAMED_PLACE: &str = "bounded_buffer_named_place";
const CAPTURE: &str = "bounded_buffer_capture";

fn bounded_config(locale_id: &str) -> crate::PassConfig {
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(workspace_locale_pack_path(locale_id))
            .expect("load corpus locale pack"),
    );
    config
}

/// Split a corpus case into its TOML header and its Faber source.
fn case_sections(text: &str) -> (String, String) {
    let mut toml = String::new();
    let mut faber = String::new();
    let mut section = "";
    for line in text.lines() {
        if let Some(tag) = line.strip_prefix("+++ ") {
            section = match tag.trim() {
                "toml" => "toml",
                "faber" => "faber",
                _ => "",
            };
            continue;
        }
        match section {
            "toml" => {
                toml.push_str(line);
                toml.push('\n');
            }
            "faber" => {
                faber.push_str(line);
                faber.push('\n');
            }
            _ => {}
        }
    }
    (toml, faber)
}

fn header_scalar(toml: &str, key: &str) -> Option<String> {
    toml.lines().find_map(|line| {
        let line = line.trim();
        let rest = line.strip_prefix(key)?.trim_start().strip_prefix('=')?;
        Some(rest.trim().trim_matches('"').to_string())
    })
}

/// Every `code:issue` identity the case header demands.
fn expected_identities(toml: &str) -> Vec<String> {
    let mut identities = Vec::new();
    for line in toml.lines() {
        let line = line.trim();
        for field in ["diagnostic", "diagnostics"] {
            let Some(rest) = line.strip_prefix(field) else {
                continue;
            };
            let Some(rest) = rest.trim_start().strip_prefix('=') else {
                continue;
            };
            for part in rest.split(',') {
                let part = part
                    .trim()
                    .trim_start_matches('[')
                    .trim_end_matches(']')
                    .trim_matches('"');
                if let Some((code, _)) = part.split_once(':') {
                    if code.starts_with("SEM") {
                        identities.push(part.to_string());
                    }
                }
            }
        }
    }
    identities
}

fn corpus_reference_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference")
}

fn collect_cases(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_cases(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "fab") {
            out.push(path);
        }
    }
}

fn produced_bounded_identities(fixture: &crate::test_support::AnalyzedFixture) -> Vec<String> {
    fixture
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error())
        .filter_map(|diagnostic| {
            let issue_name = issue(diagnostic)?;
            (issue_name == NAMED_PLACE || issue_name == CAPTURE).then(|| {
                format!(
                    "{}:{issue_name}",
                    crate::semantic_spec(diagnostic.kind).code
                )
            })
        })
        .collect()
}

fn is_bounded_exemplar(path: &Path, toml: &str) -> bool {
    path.components().any(|component| {
        component
            .as_os_str()
            .to_string_lossy()
            .starts_with("bounded-")
    }) || expected_identities(toml)
        .iter()
        .any(|identity| identity.ends_with(NAMED_PLACE) || identity.ends_with(CAPTURE))
}

fn bounded_lowering_failure(
    path: &Path,
    toml: &str,
    fixture: &crate::test_support::AnalyzedFixture,
) -> bool {
    is_bounded_exemplar(path, toml)
        && fixture.diagnostics.iter().any(|diagnostic| {
            diagnostic.is_error() && diagnostic.kind == crate::SemanticErrorKind::LoweringError
        })
}

#[test]
fn bounded_exemplar_parse_failure_is_not_skipped() {
    let fixture = analyze_source_with_config("functio (", bounded_config("en"));
    let path = Path::new("reject/bounded-value-container-read/broken.fab");
    assert!(bounded_lowering_failure(
        path,
        "kind = \"accept\"",
        &fixture
    ));
    let other = Path::new("reject/other/broken.fab");
    assert!(bounded_lowering_failure(
        other,
        "diagnostic = \"SEM067:bounded_buffer_capture\"",
        &fixture
    ));
    assert!(!bounded_lowering_failure(
        other,
        "kind = \"reject\"",
        &fixture
    ));
}

#[test]
fn corpus_reference_bounded_exemplars_agree_with_semantic_analysis() {
    let root = corpus_reference_root();
    let mut cases = Vec::new();
    collect_cases(&root, &mut cases);
    cases.sort();
    assert!(
        cases.len() > 1000,
        "corpus/reference discovery found only {} cases",
        cases.len()
    );

    let mut violations = Vec::new();
    for path in &cases {
        let Ok(text) = fs::read_to_string(path) else {
            continue;
        };
        let (toml, source) = case_sections(&text);
        let Some(kind) = header_scalar(&toml, "kind") else {
            continue;
        };
        let locale = header_scalar(&toml, "locale").unwrap_or_else(|| "en".into());
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(path)
            .display()
            .to_string();
        let fixture = analyze_source_with_config(&source, bounded_config(&locale));
        // Bounded rejection exemplars must reach semantic analysis: a parse
        // failure must not hide a missing diagnostic.
        if fixture.diagnostics.iter().any(|diagnostic| {
            diagnostic.is_error() && diagnostic.kind == crate::SemanticErrorKind::LoweringError
        }) {
            if bounded_lowering_failure(path, &toml, &fixture) {
                violations.push(format!("{rel}: bounded exemplar failed to parse or lower"));
            }
            continue;
        }
        let produced = produced_bounded_identities(&fixture);
        if kind == "reject" {
            let wanted = expected_identities(&toml)
                .into_iter()
                .filter(|identity| identity.ends_with(NAMED_PLACE) || identity.ends_with(CAPTURE))
                .collect::<Vec<_>>();
            for identity in &wanted {
                if !produced.contains(identity) {
                    violations.push(format!("{rel}: bounded refusal {identity} missing"));
                }
            }
            for identity in &produced {
                if !wanted.contains(identity) {
                    violations.push(format!("{rel}: unexpected bounded refusal {identity}"));
                }
            }
        } else if !produced.is_empty() {
            violations.push(format!("{rel}: accept case refused with {produced:?}"));
        }
    }
    assert!(
        violations.is_empty(),
        "corpus/reference disagrees with bounded-value analysis: {violations:#?}"
    );
}
