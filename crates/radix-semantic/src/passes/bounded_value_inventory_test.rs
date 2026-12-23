//! Corpus and Norma inventory for bounded-buffer named-place acquisitions.
//!
//! Bounded buffers are explicit inline values: an unmarked bind, store,
//! construction field, container read, field return, or closure capture from
//! a named place is refused (SEM067). This sweep drives the real analyzer
//! (clif-jit default target) over every `+++ faber` code section under
//! `corpus/` and `native/norma/` whose text mentions a bounded-buffer type
//! spelling, using each file's declared locale. Accept-surface sources must
//! raise none of the acquisition issues; reject fixtures that declare a
//! `SEM067:issue` must raise exactly those issues, with their declared
//! multiplicity and no undeclared acquisition issue. A section whose analysis
//! stops before HIR never ran the acquisition checks: it is never counted as
//! analyzed — declared SEM067 oracles fail, intentional early refusals must
//! have raised what they declare, module members of multi-source packages are
//! unresolvable single-file, and anything else is reported by name.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use radix_diagnostics::DiagnosticId;
use radix_target::Target;

use crate::PassConfig;
use crate::locale::LocalePack;
use crate::test_support::analyze_source_with_config;

/// The three bounded-buffer acquisition refusals: unmarked named-place bind or store,
/// the construction-field/field-store site, and the closure capture.
const ACQUISITION_IDS: [DiagnosticId; 3] = [
    DiagnosticId::ExplicitValueNeedsMarker,
    DiagnosticId::BoundedBufferNamedPlace,
    DiagnosticId::BoundedBufferCapture,
];

/// Text that can introduce a bounded buffer: sized cord spellings, or a
/// sized collection in either locale. The conservative line scan also admits
/// some unsized collections; analysis determines whether they acquire a buffer.
fn mentions_bounded_type(text: &str) -> bool {
    for spelling in ["ascii<", "string<", "octeti<", "chorda<"] {
        if text.contains(spelling) {
            return true;
        }
    }
    let collections = ["list<", "lista<", "queue<", "ordo<", "stack<", "acervus<"];
    // Current bounded collection syntax uses a bracketed extent, including
    // Latin spellings. Search the rest of the line conservatively: extra
    // candidates are harmless, while missed rejects defeat the inventory.
    if collections.iter().any(|name| {
        text.match_indices(name).any(|(start, _)| {
            text[start..].lines().next().is_some_and(|line| {
                line.split(',')
                    .skip(1)
                    .any(|part| part.trim_start().starts_with('['))
            })
        })
    }) {
        return true;
    }
    (text.contains("size") || text.contains("magnitudo"))
        && collections.iter().any(|name| text.contains(name))
}

/// Split a fixture into its `+++ <kind>` sections in file order.
fn split_sections(text: &str) -> Vec<(String, String)> {
    let mut sections: Vec<(String, String)> = Vec::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("+++") {
            sections.push((rest.trim().to_owned(), String::new()));
        } else if let Some(last) = sections.last_mut() {
            last.1.push_str(line);
            last.1.push('\n');
        }
    }
    sections
}

fn header_line(header: &str, key: &str) -> Option<String> {
    for line in header.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix(key)
            && let Some(value) = rest.trim_start().strip_prefix('=')
        {
            return Some(value.trim().trim_matches('"').to_owned());
        }
    }
    None
}

/// Declared reject oracles, `CODE:issue` strings from the `diagnostics` key.
fn declared_diagnostics(header: &str) -> Vec<String> {
    let mut declared = Vec::new();
    for line in header.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("diagnostics")
            && let Some(open) = rest.find('[')
            && let Some(close) = rest[open..].find(']')
        {
            for entry in rest[open + 1..open + close].split(',') {
                let entry = entry.trim().trim_matches('"');
                if !entry.is_empty() {
                    declared.push(entry.to_owned());
                }
            }
        }
    }
    declared
}

/// Whether the section never reached semantic analysis: parsing (or an early
/// pre-lowering failure) produced no HIR, so no acquisition check ran over it.
/// Returns the raised error issues for the failure report. A section with a
/// report is never a clean inventory result and is never counted as analyzed.
fn unanalyzed_report(analyzed: &crate::test_support::AnalyzedFixture) -> Option<Vec<String>> {
    if analyzed.hir.is_some() {
        return None;
    }
    Some(
        analyzed
            .diagnostics
            .iter()
            .filter(|diagnostic| diagnostic.is_error())
            .map(|diagnostic| {
                diagnostic
                    .diagnostic_id
                    .map(|id| id.code().to_owned())
                    .unwrap_or_else(|| format!("{:?}", diagnostic.kind))
            })
            .collect(),
    )
}

/// Whether the raised acquisition issues match the declared `SEM067:` oracles
/// exactly, as multisets: a reject fixture must raise every declared issue with
/// its intended multiplicity and no additional acquisition issue.
fn acquisition_sets_match(found: &[&str], wanted: &[&str]) -> bool {
    let mut actual: Vec<&str> = found.to_vec();
    let mut expected: Vec<&str> = wanted.to_vec();
    actual.sort_unstable();
    expected.sort_unstable();
    actual == expected
}

fn repo_root() -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../");
    root.canonicalize().expect("repository root resolves")
}

fn collect_fab_files(dir: &Path, found: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_fab_files(&path, found);
        } else if path.extension().is_some_and(|ext| ext == "fab") {
            found.push(path);
        }
    }
}

fn sweep_sources(root: &Path) -> Vec<(String, String)> {
    let mut files = Vec::new();
    collect_fab_files(&root.join("corpus"), &mut files);
    collect_fab_files(&root.join("native/norma"), &mut files);
    files.sort();
    files
        .into_iter()
        .filter_map(|path| {
            let text = fs::read_to_string(&path).ok()?;
            if mentions_bounded_type(&text) {
                Some((
                    path.strip_prefix(root)
                        .unwrap_or(&path)
                        .display()
                        .to_string(),
                    text,
                ))
            } else {
                None
            }
        })
        .collect()
}

#[test]
fn bounded_type_inventory_recognizes_bracketed_extents_in_both_locales() {
    for source in [
        "let list<signed, [4]> xs ← [1]",
        "sit lista<signatus, [4]> xs ← [1]",
        "let queue<signed,  [4]> xs ← []",
        "sit acervus<signatus, [4]> xs ← []",
    ] {
        assert!(mentions_bounded_type(source), "{source}");
    }
    assert!(!mentions_bounded_type("let list<signed> xs ← []"));
}

#[test]
fn corpus_and_norma_surface_has_no_unmarked_bounded_acquisition() {
    let root = repo_root();
    let mut packs: HashMap<String, LocalePack> = HashMap::new();
    let mut analyzed_sections = 0usize;
    let mut declared_sem067_files = 0usize;
    let mut module_members: Vec<(String, Vec<String>)> = Vec::new();
    let mut early_reject_sections = 0usize;
    let mut unanalyzed: Vec<(String, Vec<String>)> = Vec::new();
    for (label, text) in sweep_sources(&root) {
        let sections = split_sections(text.as_str());
        let header = sections
            .iter()
            .find(|(kind, _)| kind == "toml")
            .map(|(_, body)| body.as_str())
            .unwrap_or_default();
        let code_bodies: Vec<&str> = sections
            .iter()
            .filter(|(kind, _)| kind == "faber")
            .map(|(_, body)| body.as_str())
            .collect();
        if code_bodies.is_empty() {
            continue;
        }
        let locale = header_line(header, "locale").unwrap_or_else(|| "en".to_owned());
        let declared = declared_diagnostics(header);
        let multi_source = fs::read_dir(root.join(&label).parent().unwrap_or(Path::new("")))
            .map(|entries| {
                entries
                    .flatten()
                    .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "fab"))
                    .count()
                    > 1
            })
            .unwrap_or(false);
        for source in code_bodies {
            let pack = packs
                .entry(locale.clone())
                .or_insert_with(|| {
                    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(&locale))
                        .expect("load the file's locale pack")
                })
                .clone();
            let mut config = PassConfig::for_target(Target::MirClif);
            config.locale_pack = Some(pack);
            let analyzed = analyze_source_with_config(source, config);
            if let Some(report) = unanalyzed_report(&analyzed) {
                // The section never reached the acquisition surface, so it is
                // never counted as analyzed and never passes silently: a
                // declared SEM067 oracle is unreachable and fails, an
                // intentional reject that refuses at parse or typecheck must
                // have raised what it declares, and everything else is a
                // module member (unresolvable single-file) or a reported
                // unreachable accept surface.
                if declared
                    .iter()
                    .filter_map(|entry| DiagnosticId::from_code(entry))
                    .any(|id| ACQUISITION_IDS.contains(&id))
                {
                    panic!(
                        "{label} declares bounded-acquisition rejects but never reached semantic analysis: {report:?}"
                    );
                }
                let declared_codes: Vec<&str> = declared
                    .iter()
                    .map(String::as_str)
                    .filter(|entry| DiagnosticId::from_code(entry).is_some())
                    .collect();
                if !declared_codes.is_empty() {
                    for want in declared_codes {
                        assert!(
                            report.iter().any(|raised| raised == want),
                            "{label} declares {want} but stopped before semantic analysis with {report:?}"
                        );
                    }
                    early_reject_sections += 1;
                } else if multi_source {
                    module_members.push((label.clone(), report));
                } else {
                    unanalyzed.push((label.clone(), report));
                }
                continue;
            }
            let found: Vec<&str> = analyzed
                .diagnostics
                .iter()
                .filter(|diagnostic| diagnostic.is_error())
                .filter_map(|diagnostic| diagnostic.diagnostic_id)
                .filter(|id| ACQUISITION_IDS.contains(id))
                .map(DiagnosticId::code)
                .collect();
            let wanted: Vec<&str> = declared
                .iter()
                .filter_map(|entry| DiagnosticId::from_code(entry))
                .filter(|id| ACQUISITION_IDS.contains(id))
                .map(DiagnosticId::code)
                .collect();
            if wanted.is_empty() {
                assert!(
                    found.is_empty(),
                    "unmarked bounded-buffer acquisition in {label}: {found:?}"
                );
            } else {
                assert!(
                    acquisition_sets_match(&found, &wanted),
                    "{label} declares bounded-acquisition rejects {wanted:?} but analysis raised exactly {found:?}"
                );
                declared_sem067_files += 1;
            }
            analyzed_sections += 1;
        }
    }

    eprintln!(
        "inventory: {analyzed_sections} analyzed, {declared_sem067_files} SEM067 rejects, \
         {early_reject_sections} early refusals (declared non-SEM067), {} multi-source sections, \
         {} unreachable accept surfaces",
        module_members.len(),
        unanalyzed.len(),
    );
    for (label, report) in &module_members {
        eprintln!("  unanalyzed multi-source section {label}: {report:?}");
    }
    for (label, report) in &unanalyzed {
        eprintln!("  unreachable accept surface {label}: {report:?}");
    }
    assert!(
        analyzed_sections >= 200,
        "inventory analyzed only {analyzed_sections} bounded-type sources; corpus or Norma path resolution broke"
    );
    assert!(
        declared_sem067_files >= 8,
        "only {declared_sem067_files} sources declared a SEM067 reject; the sweep stopped seeing the fixtures"
    );
}

#[test]
fn unanalyzed_report_flags_parse_failure_but_not_analyzed_errors() {
    let analyze = |source: &str| {
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(
            LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
                .expect("load English locale pack"),
        );
        analyze_source_with_config(source, config)
    };
    // A source that fails to parse produces no HIR: the sweep must report it
    // instead of counting the section as analyzed.
    let broken = analyze("main {\n    let ← ← ←\n}\n");
    assert!(
        broken.hir.is_none(),
        "fixture must actually fail to parse for this guard to mean anything"
    );
    let report =
        unanalyzed_report(&broken).expect("parse failure must produce an unanalyzed report");
    assert!(!report.is_empty(), "parse-failure report lists its errors");

    // A semantic error raised after lowering keeps its HIR: the acquisition
    // surface ran, so the section is analyzed and carries no report.
    let captured = analyze(
        "main {\n    let list<signed, size 4> values ← [1]\n    let () → signed read ← fn () → signed ∴ values[0]\n    print read()\n}\n",
    );
    assert!(
        captured
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.is_error()),
        "fixture must actually raise a post-lowering error for this guard to mean anything"
    );
    assert!(captured.hir.is_some(), "borrow errors keep the lowered HIR");
    assert_eq!(unanalyzed_report(&captured), None);
}

#[test]
fn acquisition_sets_match_is_exact_with_multiplicity() {
    // Exact one-for-one match.
    assert!(acquisition_sets_match(&["a"], &["a"]));
    // Intended multiplicity: two declared, two raised.
    assert!(acquisition_sets_match(&["a", "a"], &["a", "a"]));
    // Order does not matter.
    assert!(acquisition_sets_match(&["b", "a"], &["a", "b"]));
    // A second undeclared acquisition issue must refuse the fixture.
    assert!(!acquisition_sets_match(&["a", "b"], &["a"]));
    // A declared issue the analysis did not raise must refuse the fixture.
    assert!(!acquisition_sets_match(&["a"], &["a", "a"]));
    // A different issue where another was declared must refuse the fixture.
    assert!(!acquisition_sets_match(&["a"], &["b"]));
}
