//! End-to-end tests for `for ... (while | until) <cond>` (`dum` / `donec`) termination guards (#4939, #8186).

use std::fs;
use std::path::{Path, PathBuf};

use radix_module::Output;
use radix_module::codegen::{Target, generate_from_analyzed};
use radix_module::diagnostics::DiagnosticId;
use radix_module::driver::{AnalyzeRequest, AnalyzedModule, Config, Session, analyze_source};
use radix_module::locale::{KeywordSurface, LocalePack};
#[cfg(feature = "interpreter")]
use radix_module::mir::{BufferHost, run_analyzed};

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

#[cfg(feature = "interpreter")]
fn run_stdout(unit: &mut AnalyzedModule) -> Vec<String> {
    let mut host = BufferHost::default();
    run_analyzed(unit, &mut host).expect("MIR execution should succeed");
    host.stdout_lines
}

#[cfg(feature = "interpreter")]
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
        let mut unit = analyze_with_locale(rel_path, &source, locale)
            .unwrap_or_else(|diags| panic!("{rel_path} failed analysis: {diags:?}"));
        let actual = run_stdout(&mut unit);
        assert_eq!(actual, expected_lines, "{rel_path} stdout mismatch");
    }
}

#[cfg(all(feature = "hir-faber", feature = "hir-fhir", feature = "interpreter"))]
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
        let loaded = radix_module::hir::artifact::load_fhir_sexp(&bytes).expect("FHIR decode");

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
        let mut reparsed =
            analyze_with_locale("roundtrip.fab", &rendered_direct.code, locale).unwrap_or_else(|diags| {
                panic!("{rel_path}: reparsed roundtrip failed: {diags:?}\n{}", rendered_direct.code)
            });
        assert_eq!(run_stdout(&mut reparsed), expected_lines);
    }
}

#[test]
fn hir_source_emitters_preserve_until_guard_logic() {
    let bounded_until = r#"
main {
    let list<i32> xs ← [3, -1, 5, 0, 9]
    mut i32 acc ← 0
    for from xs let x until x ≡ 0 if x ≻ 0 {
        acc ← acc + x
    }
    print acc
}
"#;
    let bounded_while = r#"
main {
    let list<i32> xs ← [3, -1, 5, 0, 9]
    mut i32 acc ← 0
    for from xs let x while x ≢ 0 if x ≻ 0 {
        acc ← acc + x
    }
    print acc
}
"#;
    let bounded_until_unit = analyze_with_locale("bounded-until.fab", bounded_until, "en")
        .unwrap_or_else(|diags| panic!("bounded-until.fab failed analysis: {diags:?}"));
    let bounded_while_unit = analyze_with_locale("bounded-while.fab", bounded_while, "en")
        .unwrap_or_else(|diags| panic!("bounded-while.fab failed analysis: {diags:?}"));
    let (_header, full_until_source, _stdout) = read_fab_sections("corpus/reference/keyword/donec/donec-en.fab");
    let full_until_unit = analyze_with_locale("donec-en.fab", &full_until_source, "en")
        .unwrap_or_else(|diags| panic!("donec-en.fab failed analysis: {diags:?}"));
    let (_header, full_while_source, _stdout) = read_fab_sections("corpus/reference/keyword/itera/while-guard-en.fab");
    let full_while_unit = analyze_with_locale("while-guard-en.fab", &full_while_source, "en")
        .unwrap_or_else(|diags| panic!("while-guard-en.fab failed analysis: {diags:?}"));
    let pack = pack_for("en");
    let surface = KeywordSurface::new(&pack);

    #[cfg(feature = "hir-rust")]
    {
        for unit in [
            &bounded_until_unit,
            &bounded_while_unit,
            &full_until_unit,
            &full_while_unit,
        ] {
            let Output::Rust(out) = generate_from_analyzed(Target::HirRust, unit, &surface).expect("rust emit") else {
                panic!("expected rust output");
            };
            assert!(
                out.code.contains("break;"),
                "rust must emit termination guard break:\n{}",
                out.code
            );
        }
    }

    #[cfg(feature = "hir-ts")]
    {
        for unit in [&bounded_until_unit, &bounded_while_unit] {
            let Output::TypeScript(out) =
                generate_from_analyzed(Target::HirTypeScript, unit, &surface).expect("ts emit")
            else {
                panic!("expected ts output");
            };
            assert!(
                out.code.contains("break;"),
                "ts must emit termination guard break:\n{}",
                out.code
            );
        }
    }

    #[cfg(feature = "hir-go")]
    {
        for unit in [&bounded_until_unit, &bounded_while_unit] {
            let Output::Go(out) = generate_from_analyzed(Target::HirGo, unit, &surface).expect("go emit") else {
                panic!("expected go output");
            };
            assert!(
                out.code.contains("break"),
                "go must emit termination guard break:\n{}",
                out.code
            );
        }
    }

    #[cfg(feature = "hir-python")]
    {
        for unit in [&bounded_until_unit, &bounded_while_unit] {
            let Output::Python(out) = generate_from_analyzed(Target::HirPython, unit, &surface).expect("python emit")
            else {
                panic!("expected python output");
            };
            assert!(
                out.code.contains("break"),
                "python must emit termination guard break:\n{}",
                out.code
            );
        }
    }

    #[cfg(feature = "hir-swift")]
    {
        for unit in [&bounded_until_unit, &bounded_while_unit] {
            let Output::Swift(out) = generate_from_analyzed(Target::HirSwift, unit, &surface).expect("swift emit")
            else {
                panic!("expected swift output");
            };
            assert!(
                out.code.contains("break"),
                "swift must emit termination guard break:\n{}",
                out.code
            );
        }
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
