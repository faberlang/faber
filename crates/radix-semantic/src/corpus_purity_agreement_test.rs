//! The callable-purity corpus exemplars and the semantic layer agree.
//!
//! Walking every purity-family case under `corpus/reference` (the
//! `reject/callable-purity`, `reject/pure-host-effect`, `reject/pure-impure-call`,
//! `modifier/purus`, and `modifier/capture-pure` suites) through the production
//! analysis entry point proves the three enforcement rules of the callable-purity
//! work against the shipped exemplars, not only against inline fixtures: the
//! capture-free default rejects `ego` captures (`E0887`), `pure` closures reject
//! outer-capture mutations (`E0980`), host effects (`E0981`) and impure calls
//! (`E0982`), and accept exemplars stay clean. Cases that import a sibling module
//! cannot be judged here — this harness resolves no imports — and are skipped;
//! the programmatic import-contract tests in `callable_purity_test.rs` and the
//! corpus runner cover them. Unrelated diagnostics outside the purity family are
//! not judged, matching the bounded-agreement harness this mirrors.

use crate::locale::{LocalePack, workspace_locale_pack_path};
use crate::test_support::analyze_source_with_config;
use radix_diagnostics::DiagnosticId;
use radix_target::Target;
use std::fs;
use std::path::{Path, PathBuf};

/// Every callable-purity diagnostic identity the walked suites may demand.
const PURITY_IDS: [DiagnosticId; 4] = [
    DiagnosticId::ClosureCaptureForbidden,
    DiagnosticId::PureCaptureMutationForbidden,
    DiagnosticId::PureHostEffectForbidden,
    DiagnosticId::PureImpureCallForbidden,
];

/// The corpus suites whose exemplars exercise the purity-family rules.
const SUITES: [&str; 5] = [
    "reject/callable-purity",
    "reject/pure-host-effect",
    "reject/pure-impure-call",
    "modifier/purus",
    "modifier/capture-pure",
];

fn purity_config(locale_id: &str) -> crate::PassConfig {
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(workspace_locale_pack_path(locale_id))
            .expect("load corpus locale pack"),
    );
    config
}

/// Split a corpus case into its TOML header and its Faber source. Co-located
/// `+++ faber test` sections join the source.
fn case_sections(text: &str) -> (String, String) {
    let mut toml = String::new();
    let mut faber = String::new();
    let mut section = "";
    for line in text.lines() {
        if let Some(tag) = line.strip_prefix("+++ ") {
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

fn produced_purity_identities(fixture: &crate::test_support::AnalyzedFixture) -> Vec<DiagnosticId> {
    fixture
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error())
        .filter_map(|diagnostic| diagnostic.diagnostic_id)
        .filter(|id| PURITY_IDS.contains(id))
        .collect()
}

#[test]
fn purity_corpus_exemplars_agree_with_semantic_analysis() {
    let root = corpus_reference_root();
    let mut cases = Vec::new();
    for suite in SUITES {
        let suite_root = root.join(suite);
        assert!(
            suite_root.is_dir(),
            "missing purity corpus suite: {}",
            suite_root.display()
        );
        collect_cases(&suite_root, &mut cases);
    }
    cases.sort();
    assert!(
        cases.len() >= 20,
        "purity corpus discovery found only {} cases",
        cases.len()
    );

    let mut judged = 0usize;
    let mut violations = Vec::new();
    for path in &cases {
        let Ok(text) = fs::read_to_string(path) else {
            violations.push(format!("{}: unreadable", path.display()));
            continue;
        };
        let (toml, source) = case_sections(&text);
        if source.trim().is_empty() {
            continue;
        }
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(path)
            .display()
            .to_string();
        if source.contains("import from") || source.contains("importa ex") {
            // No imports are resolved standalone; the corpus runner and the
            // import-contract unit tests judge the imported-method rules.
            continue;
        }
        judged += 1;
        let kind = header_scalar(&toml, "kind");
        let locale = header_scalar(&toml, "locale").unwrap_or_else(|| "en".into());
        let fixture = analyze_source_with_config(&source, purity_config(&locale));
        // Purity exemplars must reach semantic analysis: a parse failure must
        // not hide a missing diagnostic.
        if fixture.diagnostics.iter().any(|diagnostic| {
            diagnostic.is_error() && diagnostic.kind == crate::SemanticErrorKind::LoweringError
        }) {
            violations.push(format!("{rel}: purity exemplar failed to parse or lower"));
            continue;
        }
        let produced = produced_purity_identities(&fixture);
        if kind.as_deref() == Some("reject") {
            let wanted = expected_identities(&toml)
                .into_iter()
                .filter(|id| PURITY_IDS.contains(id))
                .collect::<Vec<_>>();
            for id in &wanted {
                if !produced.contains(id) {
                    violations.push(format!(
                        "{rel}: purity refusal {id:?} ({}) missing",
                        id.code()
                    ));
                }
            }
            for id in &produced {
                if !wanted.contains(id) {
                    violations.push(format!(
                        "{rel}: unexpected purity refusal {id:?} ({})",
                        id.code()
                    ));
                }
            }
        } else if !produced.is_empty() {
            violations.push(format!("{rel}: accept case refused with {produced:?}"));
        }
    }
    assert!(judged > 0, "purity corpus walk judged no cases");
    assert!(
        violations.is_empty(),
        "corpus/reference disagrees with callable-purity analysis: {violations:#?}"
    );
}
