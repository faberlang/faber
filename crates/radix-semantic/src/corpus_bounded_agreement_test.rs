//! The corpus bounded-value exemplars and the semantic layer agree.
//!
//! Walking every `corpus/reference/**/*.fab` case through the production
//! analysis entry point proves two invariants of the bounded explicit-value
//! ruling that the per-fixture tests cannot: no accept case acquires a bounded
//! value from a named place or captures one in a closure, and every reject case
//! that names a bounded acquisition diagnostic produces exactly that issue.
//! Unlike the corpus runner this harness resolves no imports and selects no
//! device. Unrelated cases that do not analyze standalone are not judged;
//! bounded exemplars must parse and lower successfully.
//!
//! A sibling sweep checks selected executable corpus cases and Norma sources
//! for bounded refusals missing from their headers, and pinned refusals absent
//! from standalone analysis. Selection is textual and imports are unresolved;
//! it cannot prove agreement for every case or its runtime oracle.

use crate::locale::{LocalePack, workspace_locale_pack_path};
use crate::test_support::analyze_source_with_config;
use radix_diagnostics::DiagnosticId;
use radix_target::Target;
use std::fs;
use std::path::{Path, PathBuf};

const BOUNDED_IDS: [DiagnosticId; 2] = [
    DiagnosticId::BoundedBufferNamedPlace,
    DiagnosticId::BoundedBufferCapture,
];

fn bounded_config(locale_id: &str) -> crate::PassConfig {
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(workspace_locale_pack_path(locale_id))
            .expect("load corpus locale pack"),
    );
    config
}

/// Split a corpus case into its TOML header and its Faber source. Co-located
/// `+++ faber test` sections join the source, and a file with no sections is
/// all source (the Norma library layout).
fn case_sections(text: &str) -> (String, String) {
    let mut toml = String::new();
    let mut faber = String::new();
    let mut section = "";
    let mut saw_section = false;
    for line in text.lines() {
        if let Some(tag) = line.strip_prefix("+++ ") {
            saw_section = true;
            section = match tag.trim() {
                "toml" => "toml",
                "faber" | "faber test" => "faber",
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
    if !saw_section {
        faber = text.to_string();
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

/// Every flat `[EWI]nnnn` diagnostic code the case header demands.
fn expected_identities(toml: &str) -> Vec<DiagnosticId> {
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
                if let Some(id) = DiagnosticId::from_code(part) {
                    identities.push(id);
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

fn produced_bounded_identities(
    fixture: &crate::test_support::AnalyzedFixture,
) -> Vec<DiagnosticId> {
    fixture
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error())
        .filter_map(|diagnostic| diagnostic.diagnostic_id)
        .filter(|id| BOUNDED_IDS.contains(id))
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
        .any(|id| BOUNDED_IDS.contains(id))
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
    let capture_header = format!(
        "diagnostic = \"{}\"",
        DiagnosticId::BoundedBufferCapture.code()
    );
    assert!(bounded_lowering_failure(other, &capture_header, &fixture));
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
                .filter(|id| BOUNDED_IDS.contains(id))
                .collect::<Vec<_>>();
            for id in &wanted {
                if !produced.contains(id) {
                    violations.push(format!(
                        "{rel}: bounded refusal {id:?} ({}) missing",
                        id.code()
                    ));
                }
            }
            for id in &produced {
                if !wanted.contains(id) {
                    violations.push(format!(
                        "{rel}: unexpected bounded refusal {id:?} ({})",
                        id.code()
                    ));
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

/// Textual heuristic for selecting cases that may name a bounded buffer.
fn mentions_bounded_buffer(source: &str) -> bool {
    let bounded_word = source.contains("size") || source.contains("magnitudo");
    ["string[", "textus[", "ascii["]
        .iter()
        .any(|needle| source.contains(needle))
        || ([
            "list<", "lista<", "string<", "textus<", "ascii<", "queue<", "stack<",
        ]
        .iter()
        .any(|needle| source.contains(needle))
            && (bounded_word || source.contains(", [") || source.contains(",[")))
}

#[test]
fn bounded_sweep_selects_bracket_capacities_and_transitional_neighbors() {
    for source in [
        "string[4]",
        "textus[4]",
        "ascii[4]",
        "list<signed, [4]>",
        "queue<signed,[4]>",
        "stack<signed, size 4>",
    ] {
        assert!(mentions_bounded_buffer(source), "missed {source}");
    }
    assert!(!mentions_bounded_buffer("let signed x ← 1"));
}

/// Compare bounded diagnostic identities in selected standalone corpus and
/// Norma sources with their headers. `corpus/reference` is the sibling test
/// above, which walks every reference case unfiltered.
#[test]
fn executable_corpus_and_norma_agree_with_bounded_analysis() {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut cases = Vec::new();
    for root in ["corpus", "native/norma"] {
        collect_cases(&base.join(root), &mut cases);
    }
    cases.sort();

    let mut swept = 0usize;
    let mut violations = Vec::new();
    for path in &cases {
        let rel = path
            .strip_prefix(&base)
            .unwrap_or(path)
            .display()
            .to_string();
        if rel.starts_with("corpus/reference/") {
            continue;
        }
        let Ok(text) = fs::read_to_string(path) else {
            continue;
        };
        let (toml, source) = case_sections(&text);
        if source.trim().is_empty() {
            continue;
        }
        let bounded_suite = path.components().any(|component| {
            component
                .as_os_str()
                .to_string_lossy()
                .starts_with("bounded")
        });
        if !rel.starts_with("native/norma") && !bounded_suite && !mentions_bounded_buffer(&source) {
            continue;
        }
        swept += 1;
        let locale = header_scalar(&toml, "locale").unwrap_or_else(|| "en".into());
        let fixture = analyze_source_with_config(&source, bounded_config(&locale));
        let produced = produced_bounded_identities(&fixture);
        let pinned = expected_identities(&toml)
            .into_iter()
            .filter(|id| BOUNDED_IDS.contains(id))
            .collect::<Vec<_>>();
        for id in &pinned {
            if !produced.contains(id) {
                violations.push(format!(
                    "{rel}: pinned bounded refusal {} missing",
                    id.code()
                ));
            }
        }
        for id in &produced {
            if !pinned.contains(id) {
                violations.push(format!(
                    "{rel}: unpinned bounded refusal {} (migrate the case with \
                     `copy`/`own`/`ref` or pin the refusal)",
                    id.code()
                ));
            }
        }
    }
    assert!(
        swept > 300,
        "the bounded sweep engaged only {swept} cases; discovery is broken"
    );
    assert!(
        violations.is_empty(),
        "executable corpus and Norma disagree with bounded-value analysis: {violations:#?}"
    );
}

/// The migrated `extend` bounded-receiver case refuses for its own reason
/// only: the ruled return acquisition must not fire once the case returns an
/// explicit copy.
#[test]
fn extende_bounded_receiver_case_pins_only_its_own_refusal() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
        "../../corpus/behavior/list-extend/extende-refuses-a-bounded-receiver-by-name/main.fab",
    );
    let text = fs::read_to_string(&path).expect("read the corpus case");
    let (toml, source) = case_sections(&text);
    let fixture = analyze_source_with_config(&source, bounded_config("la"));
    let codes: Vec<String> = fixture
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error())
        .map(|diagnostic| {
            diagnostic
                .diagnostic_id
                .map(|id| id.code().to_string())
                .unwrap_or_default()
        })
        .collect();
    assert_eq!(
        codes,
        vec!["E1135".to_string()],
        "the case must refuse exactly as its header pins"
    );
    assert!(
        expected_identities(&toml)
            .iter()
            .all(|id| id.code() == "E1135"),
        "the case header must pin only the extend receiver refusal"
    );
}
