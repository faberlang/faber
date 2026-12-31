//! Corpus-wide re-emit gate (fmtsw1).
//!
//! The 2026-08-27 format sweep re-emitted the whole exempla corpus through the
//! HIR-backed Faber emitter before it was lossless, and dropped authored
//! constructs in dozens of files without any guard noticing. This gate runs the
//! same pipeline over every corpus exemplum and checks two things:
//!
//! 1. the post-emit meaning re-validation (`hir_meaning_diverged`) holds;
//! 2. the multiset of program-section string literals, comment lines, and locale-neutral annotation
//!    counts survives — constructs the HIR cannot carry (a named hole or top-level statements
//!    lowering drops) are invisible to the meaning fingerprint, so their strings and comments are
//!    the witness.
//!
//! Files that cannot analyze (the negative exempla) are skipped: `format`
//! refuses error documents by design. Known gaps are listed with their cause
//! and owner; a listed file that starts passing fails the gate so the list
//! stays honest.

use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::driver::{Config, LocalePackLoader, Session};
use crate::locale::LocalePack;
use crate::reemit_faber;
use std::collections::BTreeMap;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Meaning divergences that exist today. Each needs a fix outside the emitter
/// leaf (or an exemplum repair) and is tracked here so the gate stays green
/// only while the list is exact.
const KNOWN_MEANING_GAPS: &[(&str, &str)] = &[];

/// Files the structure check refuses (`CODEGEN006` / `ast_construct_dropped`): HIR keeps no
/// representation for the construct, so a re-emit would silently delete it.
const EXPECTED_STRUCTURE_REFUSALS: &[(&str, &str)] = &[(
    "behavior/probandum-suite/probandum-suite-holding-only-an-empty-nested-suite-is-accepted/main.fab",
    "empty suites lower to no HIR item; re-emission must fail closed rather than drop one",
)];

/// Witness losses (strings, comments, annotation heads) the meaning fingerprint cannot see.
/// Both profiles now keep every witness: the public export once lost strings in 53 files it
/// projects without the workspace-only surfaces, and that list emptied, so one exact empty
/// baseline holds for the full and the public build alike.
const KNOWN_STRING_LOSS: &[(&str, &str)] = &[];

fn corpus_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus")
}

/// Parsed workspace packs, shared across the whole corpus walk: re-parsing
/// the same 300 KB `pack.toml` per exemplum (test-side emit pack plus the
/// driver's own frontmatter resolution) dominated the gate. `Clone` copies
/// the parsed rows; no assertion or locale surface changes.
type PackCache = HashMap<String, LocalePack>;

/// Load `locale/pack.toml` from the workspace root through `cache`.
fn cached_pack(locale: &str, cache: &Mutex<PackCache>) -> Result<LocalePack, String> {
    let mut cache = cache.lock().expect("pack cache poisoned");
    if let Some(pack) = cache.get(locale) {
        return Ok(pack.clone());
    }
    let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale))
        .map_err(|err| err.to_string())?;
    cache.insert(locale.to_owned(), pack.clone());
    Ok(pack)
}

fn collect_fab(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<_> = fs::read_dir(dir)
        .unwrap_or_else(|err| panic!("read {}: {err}", dir.display()))
        .map(|entry| entry.expect("dir entry").path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_fab(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "fab") {
            out.push(path);
        }
    }
}

/// Reader locale from the leading `+++` frontmatter block; product default `en`.
fn frontmatter_locale(source: &str) -> String {
    let Some(rest) = source.strip_prefix("+++\n") else {
        return "en".to_owned();
    };
    let header = rest.split("\n+++").next().unwrap_or("");
    header
        .lines()
        .find_map(|line| {
            let value = line
                .strip_prefix("locale")?
                .trim_start()
                .strip_prefix('=')?
                .trim();
            Some(value.trim_matches('"').to_owned())
        })
        .unwrap_or_else(|| "en".to_owned())
}

fn strip_frontmatter(source: &str) -> &str {
    let first_line = source.lines().next().unwrap_or("");
    if !first_line.starts_with("+++") {
        // Raw Faber may precede later stream sections. Its program is the prefix.
        if let Some(offset) = source
            .match_indices("\n+++")
            .map(|(offset, _)| offset)
            .next()
        {
            return &source[..offset];
        }
        return source;
    }

    let mut offset = 0;
    let mut content_start = 0;
    let mut in_program = false;
    let mut legacy_header = false;
    for line in source.split_inclusive('\n') {
        let marker = line.trim_end_matches(['\r', '\n']);
        if marker.starts_with("+++") {
            if in_program {
                return &source[content_start..offset];
            }
            if marker == "+++ faber" || (marker == "+++" && legacy_header) {
                in_program = true;
                content_start = offset + line.len();
            } else if offset == 0 {
                legacy_header = marker == "+++" || marker == "+++ toml";
            }
        }
        offset += line.len();
    }
    if in_program {
        &source[content_start..]
    } else {
        ""
    }
}

/// Multiset of witnesses the meaning fingerprint cannot see: string literal
/// contents, `#` comment lines (trimmed), and annotation count (locale-neutral).
fn string_literals(source: &str) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    let chars: Vec<char> = strip_frontmatter(source).chars().collect();
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '#' => {
                let start = i;
                while i < chars.len() && chars[i] != '\n' {
                    i += 1;
                }
                let comment: String = chars[start..i].iter().collect();
                *counts
                    .entry(format!("comment:{}", comment.trim_end()))
                    .or_insert(0) += 1;
            }
            '@' => {
                let mut j = i + 1;
                while j < chars.len() && chars[j] == ' ' {
                    j += 1;
                }
                while j < chars.len() && (chars[j].is_alphanumeric() || chars[j] == '_') {
                    j += 1;
                }
                *counts.entry("annotation".to_owned()).or_insert(0) += 1;
                i = j;
            }
            '"' | '«' => {
                let close = if chars[i] == '"' { '"' } else { '»' };
                i += 1;
                let start = i;
                while i < chars.len() && chars[i] != close {
                    if chars[i] == '\\' {
                        i += 1;
                    }
                    i += 1;
                }
                // The literal's text is the witness, not its delimiters: the
                // emitter canonicalizes between `"…"` and `«…»` by content
                // (guillemets when the text holds `"` or a newline).
                let literal: String = chars[start..i.min(chars.len())].iter().collect();
                *counts.entry(format!("literal:{literal}")).or_insert(0) += 1;
                i += 1;
            }
            _ => i += 1,
        }
    }
    counts
}

#[derive(Default)]
struct Survey {
    audited: usize,
    skipped_unanalyzable: usize,
    meaning_diverged: Vec<String>,
    structure_refused: Vec<String>,
    string_lost: Vec<String>,
}

fn survey_corpus() -> Survey {
    let root = corpus_root();
    let mut files = Vec::new();
    collect_fab(&root, &mut files);
    let mut survey = Survey::default();
    // One shared pack cache serves both the test-side emit pack and the
    // driver's internal frontmatter resolution (via the loader below), so each
    // locale's `pack.toml` parses once per gate run instead of once per exemplum.
    let packs = std::sync::Arc::new(Mutex::new(PackCache::new()));
    let loader_packs = std::sync::Arc::clone(&packs);
    let loader = LocalePackLoader::new(move |locale| cached_pack(locale, &loader_packs));
    // `Config::default()` auto-discovers the workspace locale root, which
    // would bypass the loader below (root wins over the loader). Clear it so
    // every pack resolution in this gate — the driver's frontmatter reads
    // included — goes through the shared cache. Same `locale/` files, same packs.
    let mut config = Config::default();
    config.locale_root = None;
    config.target = Target::HirFaber;
    let config = config.with_locale_pack_loader(loader);
    for path in files {
        let source = fs::read_to_string(&path).expect("read corpus file");
        let key = path
            .strip_prefix(&root)
            .expect("corpus-relative path")
            .to_string_lossy()
            .replace('\\', "/");
        let locale = frontmatter_locale(&source);
        let pack = cached_pack(&locale, &packs)
            .unwrap_or_else(|err| panic!("{locale} pack should load: {err}"));
        let session = Session::new(config.clone());
        let result = reemit_faber(&session, &pack, path.to_str().expect("utf-8 path"), &source);
        if !result.success() {
            if result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::HirMeaningDiverged))
            {
                survey.meaning_diverged.push(key);
            } else if result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::AstConstructDropped))
            {
                survey.structure_refused.push(key);
            } else {
                survey.skipped_unanalyzable += 1;
            }
            continue;
        }
        survey.audited += 1;
        let emitted = result
            .output
            .expect("successful re-emit carries output")
            .code;
        if string_literals(&source) != string_literals(&emitted) {
            survey.string_lost.push(key);
        }
    }
    survey
}

fn assert_exact(label: &str, found: &[String], known: &[(&str, &str)]) {
    // A listed file this tree does not carry cannot be audited here: the public export omits
    // whole corpus trees (`corpus/behavior/` among them), so its absence is not a fixed gap.
    // Every listed file that is present still has to match exactly.
    let root = corpus_root();
    let known: Vec<(&str, &str)> = known
        .iter()
        .copied()
        .filter(|(key, _)| root.join(key).exists())
        .collect();
    let known = known.as_slice();
    let unexpected: Vec<&String> = found
        .iter()
        .filter(|key| !known.iter().any(|(known_key, _)| known_key == key))
        .collect();
    assert!(
        unexpected.is_empty(),
        "re-emit {label} in corpus files not listed as known gaps: {unexpected:?}"
    );
    let stale: Vec<&str> = known
        .iter()
        .map(|(key, _)| *key)
        .filter(|key| !found.iter().any(|f| f == key))
        .collect();
    assert!(
        stale.is_empty(),
        "known {label} gaps that no longer occur (remove from the list): {stale:?}"
    );
}

#[test]
fn purity_reference_modifier_reemit() {
    let root = corpus_root().join("reference/modifier");
    // These files use `+++ toml` frontmatter, so select their declared
    // reader locales explicitly rather than relying on the plain `+++` helper.
    let cases = [
        ("captura/captura.fab", "la"),
        ("purus/purus.fab", "la"),
        ("capture-pure/capture-pure.fab", "en"),
    ];
    let packs = std::sync::Arc::new(Mutex::new(PackCache::new()));
    let loader_packs = std::sync::Arc::clone(&packs);
    let loader = LocalePackLoader::new(move |locale| cached_pack(locale, &loader_packs));
    let mut config = Config::default();
    config.locale_root = None;
    config.target = Target::HirFaber;
    let config = config.with_locale_pack_loader(loader);

    for (relative_path, locale) in cases {
        let path = root.join(relative_path);
        let source = fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
        let pack = cached_pack(locale, &packs)
            .unwrap_or_else(|err| panic!("{locale} pack should load: {err}"));
        let session = Session::new(config.clone());
        let first = reemit_faber(&session, &pack, path.to_str().expect("utf-8 path"), &source);
        assert!(
            first.success(),
            "first re-emit of {} failed: {:?}",
            path.display(),
            first.diagnostics
        );
        let body = first
            .output
            .expect("successful re-emit carries output")
            .code;
        assert!(
            !body.trim().is_empty(),
            "first re-emit of {} was empty",
            path.display()
        );

        let roundtrip_source = format!("+++\nlocale = \"{locale}\"\n+++\n{body}");
        let second = reemit_faber(
            &session,
            &pack,
            path.to_str().expect("utf-8 path"),
            &roundtrip_source,
        );
        assert!(
            second.success(),
            "round-trip re-emit of {} failed: {:?}",
            path.display(),
            second.diagnostics
        );
        let roundtrip_body = second
            .output
            .expect("successful round-trip carries output")
            .code;
        assert_eq!(
            body,
            roundtrip_body,
            "round-trip re-emit of {} changed its body",
            path.display()
        );
    }
}

#[test]
fn purity_format_golden() {
    let root = corpus_root().join("format");
    let cases = [
        ("modifier-captura", "la"),
        ("modifier-purus", "la"),
        ("modifier-capture-pure", "en"),
    ];
    let packs = std::sync::Arc::new(Mutex::new(PackCache::new()));
    let loader_packs = std::sync::Arc::clone(&packs);
    let loader = LocalePackLoader::new(move |locale| cached_pack(locale, &loader_packs));
    let mut config = Config::default();
    config.locale_root = None;
    config.target = Target::HirFaber;
    let config = config.with_locale_pack_loader(loader);
    let mut failures = Vec::new();

    for (stem, locale) in cases {
        let check = || -> Result<(), String> {
            let path = root.join(format!("{stem}.fab"));
            let source = fs::read_to_string(&path).map_err(|e| e.to_string())?;
            let expected = fs::read_to_string(root.join(format!("{stem}.format.expected")))
                .map_err(|e| e.to_string())?;
            let expected_body = strip_frontmatter(&expected);
            // The final newline separates the program from the following stream section.
            let expected_body = expected_body
                .strip_suffix('\n')
                .ok_or("missing section separator")?;
            if expected_body.is_empty() || !expected.contains("\n+++ text stdout\n") {
                return Err("missing expected program or following section".into());
            }
            let pack = cached_pack(locale, &packs)?;
            let session = Session::new(config.clone());
            let name = path.to_str().ok_or("non-UTF-8 path")?;
            let first = reemit_faber(&session, &pack, name, &source);
            if !first.success() {
                return Err(format!("first re-emit failed: {:?}", first.diagnostics));
            }
            let body = first.output.ok_or("missing first output")?.code;
            if body != expected_body {
                return Err(format!(
                    "golden body differs: expected {expected_body:?}, got {body:?}"
                ));
            }
            let wrapped = format!("+++\nlocale = \"{locale}\"\n+++\n{body}");
            let second = reemit_faber(&session, &pack, name, &wrapped);
            if !second.success() {
                return Err(format!("second re-emit failed: {:?}", second.diagnostics));
            }
            let second_body = second.output.ok_or("missing second output")?.code;
            if body != second_body {
                return Err(format!(
                    "second body differs: first {body:?}, second {second_body:?}"
                ));
            }
            Ok(())
        };
        if let Err(err) = check() {
            failures.push(format!("{stem}: {err}"));
        }
    }
    assert!(failures.is_empty(), "purity golden failures: {failures:#?}");
}

#[test]
#[ignore = "corpus-wide sweep; run with scripta/corpus-sweeps faber-reemit"]
fn corpus_reemit_keeps_meaning_and_authored_witnesses() {
    let survey = survey_corpus();
    assert!(
        survey.audited > 300,
        "the gate must audit the corpus, not skip it ({} audited, {} unanalyzable)",
        survey.audited,
        survey.skipped_unanalyzable
    );
    assert_exact(
        "meaning divergence",
        &survey.meaning_diverged,
        KNOWN_MEANING_GAPS,
    );
    assert_exact(
        "structure refusal",
        &survey.structure_refused,
        EXPECTED_STRUCTURE_REFUSALS,
    );
    assert_exact("witness loss", &survey.string_lost, KNOWN_STRING_LOSS);
}
