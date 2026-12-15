//! End-to-end tests for `for ... (while | until) <cond>` (`dum` / `donec`) termination guards (prior work, prior work).

use std::fs;
use std::path::{Path, PathBuf};

use radix_module::Output;
use radix_module::codegen::{Target, generate_from_analyzed};
use radix_module::diagnostics::DiagnosticId;
use radix_module::driver::{AnalyzeRequest, AnalyzedModule, Config, Session, analyze_source};
use radix_module::locale::{KeywordSurface, LocalePack};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn pack_for(locale: &str) -> LocalePack {
    let pack_path = radix_module::locale::workspace_locale_pack_path(locale);
    LocalePack::from_toml_path(&pack_path).unwrap_or_else(|err| panic!("installed {locale} pack should load: {err}"))
}

fn read_fab_sections(rel_path: &str) -> (String, String, Option<String>) {
    let full = repo_root().join(rel_path);
    let raw = fs::read_to_string(&full).unwrap_or_else(|err| panic!("failed to read {}: {err}", full.display()));

    let mut header = String::new();
    let mut faber = String::new();
    let mut stdout = None::<String>;
    let mut section = "";

    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("+++ ") {
            section = rest.trim();
            if section == "text stdout" {
                stdout = Some(String::new());
            }
            continue;
        }
        match section {
            "toml" => {
                header.push_str(line);
                header.push('\n');
            }
            "faber" => {
                faber.push_str(line);
                faber.push('\n');
            }
            "text stdout" => {
                if let Some(out) = stdout.as_mut() {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(line);
                }
            }
            _ => {}
        }
    }
    (header, faber, stdout)
}

fn analyze_with_locale(
    name: &str,
    source: &str,
    locale: &str,
) -> Result<AnalyzedModule, Vec<radix_module::Diagnostic>> {
    let session = Session::new(Config::default().with_locale_pack(pack_for(locale)));
    analyze_source(&session, name, source, AnalyzeRequest::default())
}

#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
const CHILD_SPEC_ENV: &str = "RADIX_FOR_UNTIL_CLIF_SPEC";
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
const STDOUT_BEGIN_MARKER: &str = "RADIX_FOR_UNTIL_STDOUT_BEGIN\n";

#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
fn run_source_stdout(name: &str, source: &str, locale: &str) -> Vec<String> {
    let spec = serde_json::json!({
        "name": name,
        "source": source,
        "locale": locale,
    });
    let child = std::process::Command::new(std::env::current_exe().expect("current test binary"))
        .args([
            "--exact",
            "for_until_guard_test::clif_jit_child_runner",
            "--nocapture",
            "--quiet",
        ])
        .env(CHILD_SPEC_ENV, spec.to_string())
        .output()
        .expect("spawn CLIF JIT child runner");
    let stderr = String::from_utf8_lossy(&child.stderr);
    assert!(
        child.status.success(),
        "{name} CLIF JIT failed (exit={:?}):\n{stderr}",
        child.status.code()
    );
    let stdout = String::from_utf8_lossy(&child.stdout);
    stdout
        .split_once(STDOUT_BEGIN_MARKER)
        .unwrap_or_else(|| panic!("{name}: missing stdout marker:\n{stdout}"))
        .1
        .lines()
        .map(ToOwned::to_owned)
        .collect()
}

#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
#[test]
fn clif_jit_child_runner() {
    use std::io::Write;
    let Some(spec) = std::env::var_os(CHILD_SPEC_ENV) else {
        return;
    };
    let parsed: serde_json::Value = serde_json::from_str(&spec.to_string_lossy()).expect("parse spec");
    let name = parsed["name"].as_str().expect("name");
    let source = parsed["source"].as_str().expect("source");
    let locale = parsed["locale"].as_str().expect("locale");

    let temp = tempfile::tempdir().expect("create tempdir");
    let file_name = std::path::Path::new(name)
        .file_name()
        .unwrap_or_else(|| std::ffi::OsStr::new("case.fab"));
    let input_path = temp.path().join(file_name);
    std::fs::write(&input_path, source).expect("write corpus source");

    print!("{STDOUT_BEGIN_MARKER}");
    let _ = std::io::stdout().flush();

    faber_cli::package::run_standalone_clif_jit_on_cpu(&input_path, Some(locale), false, &[]);
    drop(temp);
    panic!("{name}: CLIF JIT returned without executing");
}

#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
#[test]
fn positive_until_and_filter_guard_corpus_cases_execute_to_expected_stdout() {
    for (rel_path, locale) in [
        ("corpus/reference/keyword/donec/donec-en.fab", "en"),
        ("corpus/reference/keyword/donec/donec-la.fab", "la"),
        ("corpus/reference/keyword/itera/while-guard-en.fab", "en"),
        ("corpus/reference/keyword/itera/while-guard-la.fab", "la"),
        ("corpus/reference/keyword/itera/filter-guard-en.fab", "en"),
        ("corpus/reference/keyword/itera/filter-guard-la.fab", "la"),
    ] {
        let (_header, source, expected) = read_fab_sections(rel_path);
        let expected_lines: Vec<String> = expected
            .unwrap_or_else(|| panic!("{rel_path} must declare +++ text stdout"))
            .lines()
            .map(ToOwned::to_owned)
            .collect();
        let actual = run_source_stdout(rel_path, &source, locale);
        assert_eq!(actual, expected_lines, "{rel_path} stdout mismatch");
    }
}

#[cfg(all(
    feature = "hir-faber",
    feature = "hir-fhir",
    feature = "mir-clif",
    feature = "private-tests"
))]
#[test]
fn until_cases_roundtrip_through_fhir_and_faber_formatter_verbatim() {
    for (rel_path, locale, guard_words, filter_word) in [
        ("corpus/reference/keyword/donec/donec-en.fab", "en", &["until "][..], "if "),
        ("corpus/reference/keyword/donec/donec-la.fab", "la", &["donec "][..], "si "),
        (
            "corpus/reference/keyword/itera/while-guard-en.fab",
            "en",
            &["while ", "until "][..],
            "if ",
        ),
        ("corpus/reference/keyword/itera/while-guard-la.fab", "la", &["dum "][..], "si "),
    ] {
        let (_header, source, expected) = read_fab_sections(rel_path);
        let expected_lines: Vec<String> = expected.unwrap().lines().map(ToOwned::to_owned).collect();
        let unit = analyze_with_locale(rel_path, &source, locale)
            .unwrap_or_else(|diags| panic!("{rel_path} failed analysis: {diags:?}"));

        // Roundtrip through the portable FHIR artifact.
        let artifact = radix_module::hir::serialize::from_analyzed(&unit, "hash", rel_path);
        let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("FHIR encode");
        let loaded = radix_module::hir::artifact::load_hir_sexp(&bytes).expect("FHIR decode");

        let pack = pack_for(locale);
        let surface = KeywordSurface::new(&pack);
        let Output::Faber(rendered_direct) =
            generate_from_analyzed(Target::HirFaber, &unit, &surface).expect("direct faber emit")
        else {
            panic!("expected faber output");
        };
        let Output::Faber(rendered_fhir) =
            generate_from_analyzed(Target::HirFaber, &loaded, &surface).expect("fhir faber emit")
        else {
            panic!("expected faber output");
        };
        assert_eq!(
            rendered_fhir.code, rendered_direct.code,
            "{rel_path}: FHIR render must match direct render"
        );
        for guard_word in guard_words {
            assert!(
                rendered_direct.code.contains(guard_word),
                "{rel_path}: formatted source must preserve `{guard_word}` verbatim:\n{}",
                rendered_direct.code
            );
        }
        assert!(
            rendered_direct.code.contains(filter_word),
            "{rel_path}: formatted source must preserve `{filter_word}`:\n{}",
            rendered_direct.code
        );

        // Re-analyze and re-execute formatted Faber output.
        let _ = analyze_with_locale("roundtrip.fab", &rendered_direct.code, locale).unwrap_or_else(|diags| {
            panic!("{rel_path}: reparsed roundtrip failed: {diags:?}\n{}", rendered_direct.code)
        });
        assert_eq!(
            run_source_stdout("roundtrip.fab", &rendered_direct.code, locale),
            expected_lines
        );
    }
}

#[test]
fn reject_until_and_retired_range_corpus_cases_match_declared_diagnostics() {
    let cases = [
        (
            "corpus/reference/reject/itera-donec/multi-head-reject.fab",
            "en",
            DiagnosticId::ForLoopUntilMultiHeadRefused,
        ),
        (
            "corpus/reference/reject/itera-donec/thread-reject.fab",
            "en",
            DiagnosticId::ForLoopUntilThreadRefused,
        ),
        (
            "corpus/reference/reject/itera-donec/reduction-reject.fab",
            "en",
            DiagnosticId::ReduceUntilRefused,
        ),
        (
            "corpus/reference/reject/itera-donec/non-bool-reject.fab",
            "en",
            DiagnosticId::ExpressionTypeMismatch,
        ),
        (
            "corpus/reference/reject/itera-donec/if-before-until-reject.fab",
            "en",
            DiagnosticId::ForLoopUntilAfterFilter,
        ),
        (
            "corpus/reference/reject/itera-donec/duplicate-until-reject.fab",
            "en",
            DiagnosticId::ForLoopDuplicateUntil,
        ),
        (
            "corpus/reference/reject/itera-donec/duplicate-if-reject.fab",
            "en",
            DiagnosticId::ForLoopDuplicateFilter,
        ),
        (
            "corpus/reference/reject/itera-dum/mixed-while-until-reject.fab",
            "en",
            DiagnosticId::ForLoopMixedTerminationGuards,
        ),
        (
            "corpus/reference/reject/itera-dum/mixed-until-while-reject.fab",
            "en",
            DiagnosticId::ForLoopMixedTerminationGuards,
        ),
        (
            "corpus/reference/reject/itera-dum/duplicate-while-reject.fab",
            "en",
            DiagnosticId::ForLoopDuplicateWhile,
        ),
        (
            "corpus/reference/reject/itera-dum/if-before-while-reject.fab",
            "en",
            DiagnosticId::ForLoopWhileAfterFilter,
        ),
        (
            "corpus/reference/reject/itera-dum/multi-head-reject.fab",
            "en",
            DiagnosticId::ForLoopWhileMultiHeadRefused,
        ),
        (
            "corpus/reference/reject/itera-dum/thread-reject.fab",
            "en",
            DiagnosticId::ForLoopWhileThreadRefused,
        ),
        (
            "corpus/reference/reject/itera-dum/reduction-reject.fab",
            "en",
            DiagnosticId::ReduceWhileRefused,
        ),
        (
            "corpus/reference/reject/itera-dum/non-bool-reject.fab",
            "en",
            DiagnosticId::ExpressionTypeMismatch,
        ),
        (
            "corpus/reference/reject/range-keyword-retired/until-retired.fab",
            "en",
            DiagnosticId::BlockAbsent,
        ),
    ];

    for (rel_path, locale, expected_id) in cases {
        let (_header, source, _stdout) = read_fab_sections(rel_path);
        let Err(diags) = analyze_with_locale(rel_path, &source, locale) else {
            panic!("{rel_path} unexpectedly passed analysis");
        };
        let matched = diags
            .iter()
            .any(|diag| diag.diagnostic_id == Some(expected_id));
        assert!(
            matched,
            "{rel_path}: expected {expected_id:?}, got {:?}",
            diags.iter().map(|d| d.diagnostic_id).collect::<Vec<_>>()
        );
    }
}
