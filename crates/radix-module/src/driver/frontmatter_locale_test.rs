#![cfg(feature = "private-tests")]
//! Frontmatter locale integration tests. These require stdlib access and verify
//! that `+++\nlocale = "..."\n+++` frontmatter correctly selects reader packs
//! for keyword lexing and type surface resolution.

use super::compile;
use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::driver::Config;
use crate::driver::LocalePackLoader;
use crate::driver::ModuleCompileRequest;

#[test]
fn frontmatter_diagnostics_report_physical_line_and_body_source_line() {
    let config = Config::default().with_target(Target::HirRust);
    let session = crate::driver::Session::new(config);
    let source = "+++
locale = \"en\"
+++

fn broken(signed value) → signed {
    return missing
}
";
    let result = compile(&session, "locale.fab", source, ModuleCompileRequest::default());
    let diagnostic = result
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.diagnostic_id == Some(DiagnosticId::UndefinedName))
        .expect("undefined name diagnostic");

    assert_eq!(diagnostic.line, Some(6));
    assert_eq!(diagnostic.source_line.as_deref(), Some("    return missing"));
    assert_eq!(diagnostic.file, "locale.fab");
    assert!(diagnostic.phase.to_string().contains("analysis"));
}

#[test]
fn compile_rejects_unknown_frontmatter_locale() {
    let config = Config::default().with_target(Target::HirRust);
    let session = crate::driver::Session::new(config);
    let source = "+++\nlocale = \"xx\"\n+++\n\nfunctio salve() { }";
    let result = compile(&session, "locale.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::LoadFailed))
    );
}

#[test]
fn locale_unknown_diagnostic_carries_the_locale_id_it_names() {
    // LOCALE003's pack message is `unknown or invalid reader locale
    // '{locale_id}'`: every emit site supplies the arg.
    let config = Config::default().with_target(Target::HirRust);
    let session = crate::driver::Session::new(config);
    let source = "+++\nlocale = \"xx\"\n+++\n\nfunctio salve() { }";
    let result = compile(&session, "locale.fab", source, ModuleCompileRequest::default());

    let diagnostic = result
        .diagnostics
        .iter()
        .find(|d| d.diagnostic_id == Some(DiagnosticId::LoadFailed))
        .expect("LoadFailed for an unknown frontmatter locale");
    assert_eq!(
        diagnostic
            .args
            .iter()
            .find(|arg| arg.name == "locale_id")
            .map(|arg| arg.value.as_str()),
        Some("xx")
    );
}

#[test]
fn compile_rejects_frontmatter_locale_without_locale_root() {
    // `Config::default()` now discovers the workspace language packs, so this
    // test opts out explicitly to prove the no-root error path still works.
    let config = Config { locale_root: None, ..Config::default() }.with_target(Target::HirRust);
    let session = crate::driver::Session::new(config);
    let source = "+++\nlocale = \"zh-Hans\"\n+++\n\nfunctio salve() { }";
    let result = compile(&session, "locale.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::NoRoot))
    );
}

#[test]
fn compile_rejects_frontmatter_locale_with_parent_traversal() {
    let config = Config::default().with_target(Target::HirRust);
    let session = crate::driver::Session::new(config);
    let source = "+++\nlocale = \"../../etc/passwd\"\n+++\n\nfunctio salve() { }";
    let result = compile(&session, "locale.fab", source, ModuleCompileRequest::default());
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::InvalidId))
    );
}

#[test]
fn compile_rejects_frontmatter_locale_empty() {
    let config = Config::default().with_target(Target::HirRust);
    let session = crate::driver::Session::new(config);
    let source = "+++\nlocale = \"\"\n+++\n\nfunctio salve() { }";
    let result = compile(&session, "locale.fab", source, ModuleCompileRequest::default());
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::InvalidId))
    );
}

#[test]
fn compile_rejects_frontmatter_locale_absolute_path() {
    let config = Config::default().with_target(Target::HirRust);
    let session = crate::driver::Session::new(config);
    let source = "+++\nlocale = \"/etc\"\n+++\n\nfunctio salve() { }";
    let result = compile(&session, "locale.fab", source, ModuleCompileRequest::default());
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::InvalidId))
    );
}

#[test]
fn compile_rejects_frontmatter_locale_absolute_path_deep() {
    let config = Config::default().with_target(Target::HirRust);
    let session = crate::driver::Session::new(config);
    let source = "+++\nlocale = \"/etc/passwd\"\n+++\n\nfunctio salve() { }";
    let result = compile(&session, "locale.fab", source, ModuleCompileRequest::default());
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::InvalidId))
    );
}

#[test]
fn compile_rejects_frontmatter_locale_with_path_separator() {
    let config = Config::default().with_target(Target::HirRust);
    let session = crate::driver::Session::new(config);
    let source = "+++\nlocale = \"la/extra\"\n+++\n\nfunctio salve() { }";
    let result = compile(&session, "locale.fab", source, ModuleCompileRequest::default());
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::InvalidId))
    );
}

#[test]
fn compile_rejects_non_string_frontmatter_locale() {
    let config = Config::default().with_target(Target::HirRust);
    let session = crate::driver::Session::new(config);
    let source = "+++\nlocale = 42\n+++\n\nfunctio salve() { }";
    let result = compile(&session, "locale.fab", source, ModuleCompileRequest::default());
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::NotAString))
    );
}

/// LOCALE003 emit sites supply `locale_id` where the id is known and an
/// `issue` row where it is not, so the `en` pack renders every variant
/// without a missing-placeholder fallback.
#[test]
fn locale_unknown_diagnostics_render_through_the_en_pack() {
    let pack = crate::locale::LocalePack::from_toml_path(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../locale/en/pack.toml"),
    )
    .expect("en pack");
    for (id, expected_diag_id, expect) in [
        (
            "../../etc/passwd",
            DiagnosticId::InvalidId,
            "`../../etc/passwd` is not a valid locale identifier",
        ),
        ("", DiagnosticId::InvalidId, "is not a valid locale identifier"),
        ("zz-nope", DiagnosticId::NoRoot, "`zz-nope` but no language-pack root"),
    ] {
        let source = format!("+++\nlocale = \"{id}\"\n+++\n\nfn salve() {{ }}");
        let mut config = Config::default().with_target(Target::HirRust);
        if expected_diag_id == DiagnosticId::NoRoot {
            config.locale_root = None;
        }
        let session = crate::driver::Session::new(config);
        let result = compile(&session, "locale.fab", &source, ModuleCompileRequest::default());
        let diagnostic = result
            .diagnostics
            .iter()
            .find(|d| d.diagnostic_id == Some(expected_diag_id))
            .unwrap_or_else(|| panic!("no {expected_diag_id:?} for {id:?}: {:?}", result.diagnostics));
        assert!(
            diagnostic
                .args
                .iter()
                .any(|a| a.name == "locale_id" && a.value == id),
            "locale_id arg for {id:?}: {:?}",
            diagnostic.args
        );
        let rendered = pack
            .render_diagnostic_text(diagnostic)
            .expect("renders without a missing placeholder")
            .expect("pack row");
        assert!(rendered.message.contains(expect), "{expected_diag_id:?}: {}", rendered.message);
    }
}

/// Recursive copy for fixture locale directories (pack + exemplar tree).
fn copy_dir(source: &std::path::Path, destination: &std::path::Path) {
    std::fs::create_dir_all(destination).expect("fixture dir");
    for entry in std::fs::read_dir(source).expect("fixture source dir") {
        let entry = entry.expect("fixture dir entry");
        let target = destination.join(entry.file_name());
        if entry.file_type().expect("fixture entry type").is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), &target).expect("fixture file copy");
        }
    }
}

/// The root-pack memo must never serve a stale or a cached-failure pack: a
/// rewritten pack file (mtime/length change) is re-parsed on the next load,
/// a broken rewrite fails instead of returning the earlier success, and
/// failures stay retryable after the file is repaired.
#[test]
fn root_pack_loads_refresh_when_the_pack_file_changes() {
    let workspace_root = Config::default()
        .locale_root
        .expect("default config discovers the workspace locale root");
    let source_pack = workspace_root.join("en").join("pack.toml");
    assert!(source_pack.is_file(), "workspace en pack at {}", source_pack.display());

    // The pack validates its exemplar references relative to its own
    // directory, so the whole locale directory travels with the copy.
    let temp_root = std::env::temp_dir().join(format!("frontmatter-pack-memo-{}", std::process::id()));
    copy_dir(&workspace_root.join("en"), &temp_root.join("en"));

    let first = crate::driver::load_frontmatter_pack_from_root(&temp_root, "en")
        .expect("copied workspace pack loads from the temp root");

    std::fs::write(temp_root.join("en").join("pack.toml"), "not a pack = [").expect("break the pack");
    let broken = crate::driver::load_frontmatter_pack_from_root(&temp_root, "en");
    assert!(broken.is_err(), "a rewritten broken pack must not be served from the memo");

    copy_dir(&workspace_root.join("en"), &temp_root.join("en"));
    let restored = crate::driver::load_frontmatter_pack_from_root(&temp_root, "en")
        .expect("restored pack loads: memoized failures stay retryable");
    assert_eq!(first, restored, "restored pack re-parses to the same rows");

    std::fs::remove_dir_all(&temp_root).ok();
}

#[test]
fn select_detected_locale_prefers_highest_hits_and_breaks_ties_deterministically() {
    use crate::driver::select_detected_locale;

    // Strictly higher hit count wins regardless of candidate order.
    assert_eq!(select_detected_locale(1, &[(2, "la"), (4, "es"), (3, "pt-BR")]), Some("es"));
    // Exact tie strictly above baseline keeps the earlier-priority locale (first-wins),
    // never the last candidate in iteration order.
    assert_eq!(select_detected_locale(1, &[(3, "la"), (3, "es"), (3, "fr")]), Some("la"));
    assert_eq!(select_detected_locale(1, &[(2, "de"), (3, "es"), (3, "pt-BR")]), Some("es"));
    // Candidates at or below baseline never trigger a LOCALE002 advisory.
    assert_eq!(select_detected_locale(3, &[(3, "es"), (2, "de"), (0, "ru")]), None);
    assert_eq!(select_detected_locale(0, &[]), None);
}

#[test]
fn detect_other_locale_scores_real_packs_and_resolves_cognate_ties() {
    use crate::driver::detect_other_locale_in;
    use crate::locale::{LocalePack, workspace_locale_pack_path};

    fn mini_pack(
        id: &str,
        fn_kw: &str,
        ret_kw: &str,
        if_kw: &str,
        elif_kw: &str,
        else_kw: &str,
        int_ty: &str,
    ) -> LocalePack {
        let toml = format!(
            r#"
[pack]
id = "{id}"
schema_version = 2

[keywords]
functio = "{fn_kw}"
redde = "{ret_kw}"
si = "{if_kw}"
sin = "{elif_kw}"
secus = "{else_kw}"

[types]
numerus = "{int_ty}"

[llm]
system_prompt_snippet = "prompt"
exemplars = ["example"]
"#
        );
        LocalePack::from_toml_str(&toml).expect("valid synthetic locale pack")
    }

    let en = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("en pack");
    let la = LocalePack::from_toml_path(workspace_locale_pack_path("la")).expect("la pack");
    let es = mini_pack("es", "función", "retornar", "si", "sino_si", "sino", "entero");
    let fr = mini_pack("fr", "fonction", "retourner", "si", "sinon_si", "sinon", "entier");
    let de = mini_pack("de", "funktion", "zurück", "wenn", "sonstwenn", "sonst", "ganz");
    let ru = mini_pack("ru", "функция", "вернуть", "если", "иначеесли", "иначе", "целое");

    let loader = LocalePackLoader::new(move |locale_id| match locale_id {
        "en" => Ok(en.clone()),
        "la" => Ok(la.clone()),
        "es" => Ok(es.clone()),
        "fr" => Ok(fr.clone()),
        "de" => Ok(de.clone()),
        "ru" => Ok(ru.clone()),
        other => Err(format!("unknown locale {other}")),
    });
    let mut config = Config::default();
    config.locale_root = None;
    let config = config.with_locale_pack_loader(loader);
    let priority = ["en", "la", "de", "es", "fr", "ru"];

    // Distinct language detections across Germanic, Romance, Cyrillic, and Latin sources.
    assert_eq!(
        detect_other_locale_in(&config, "funktion f(ganz x) { zurück x }", None, &priority),
        Some("de")
    );
    assert_eq!(
        detect_other_locale_in(&config, "función f(entero x) { retornar x }", None, &priority),
        Some("es")
    );
    assert_eq!(
        detect_other_locale_in(&config, "fonction f(entier x) { retourner x }", None, &priority),
        Some("fr")
    );
    assert_eq!(
        detect_other_locale_in(&config, "функция f(целое x) { вернуть x }", None, &priority),
        Some("ru")
    );
    assert_eq!(
        detect_other_locale_in(&config, "functio f(signatus x) { redde x }", None, &priority),
        Some("la")
    );

    // Real cognate tie: `si` hits 1 keyword in `la`, `es`, and `fr` equally (baseline `en` hits 0).
    // First-wins priority must pick `la` (core pack) over `es`/`fr`, never last-wins `fr`.
    assert_eq!(detect_other_locale_in(&config, "si x { }", None, &priority), Some("la"));
    // Without `la`, tie between `es` and `fr` picks `es` deterministically in priority order.
    assert_eq!(
        detect_other_locale_in(&config, "si x { }", None, &["en", "es", "fr"]),
        Some("es")
    );
    // End-to-end LOCALE002 emission on untagged Latin source analyzed under default `en` baseline.
    let en_baseline = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("en pack");
    let session = crate::driver::Session::new(Config::default().with_locale_pack(en_baseline));
    let diagnostics = match crate::driver::analyze_source(
        &session,
        "untagged_la.fab",
        "functio salve(signatus x) → signatus { redde x }",
        crate::driver::AnalyzeRequest::default(),
    ) {
        Ok(_) => panic!("untagged Latin source should fail analysis under en baseline"),
        Err(diagnostics) => diagnostics,
    };
    let locale002 = diagnostics
        .iter()
        .find(|d| d.diagnostic_id == Some(DiagnosticId::SourceReadsAsOtherLocale))
        .expect("untagged Latin source should emit SourceReadsAsOtherLocale");
    assert_eq!(
        locale002
            .args
            .iter()
            .find(|a| a.name == "detected")
            .map(|a| a.value.as_str()),
        Some("la")
    );

    // Production `detect_other_locale` path using live `installed_locale_registry().detectable_ids()`
    // on a real installed-pack tie: `在` / `或` / `陷阱` hit identically in `zh-Hans` and `zh-Hant`
    // (0 hits in `en`, `la`, `ar`, `hi`, `th-TH`, `vi`). First-wins priority picks `zh-Hans`
    // over `zh-Hant` (whereas `max_by_key` previously picked last-wins `zh-Hant`).
    let zh_tie_source = "在 或 陷阱";
    let zh_tie_diags = match crate::driver::analyze_source(
        &session,
        "zh_tie.fab",
        zh_tie_source,
        crate::driver::AnalyzeRequest::default(),
    ) {
        Ok(_) => panic!("untagged Chinese tie source should fail analysis under en baseline"),
        Err(diagnostics) => diagnostics,
    };
    let zh_locale002 = zh_tie_diags
        .iter()
        .find(|d| d.diagnostic_id == Some(DiagnosticId::SourceReadsAsOtherLocale))
        .expect("untagged Chinese tie source should emit SourceReadsAsOtherLocale");
    assert_eq!(
        zh_locale002
            .args
            .iter()
            .find(|a| a.name == "detected")
            .map(|a| a.value.as_str()),
        Some("zh-Hans"),
        "production registry priority must break zh-Hans/zh-Hant tie in favor of zh-Hans"
    );
}

#[test]
fn resolve_peeled_edition_precedence_and_validation() {
    use crate::diagnostics::Edition;
    use crate::driver::{Session, peel_raw_source, resolve_peeled_edition};

    let hyginus_src = "+++\nedition = \"hyginus\"\n+++\n\nfunctio main() {}\n";
    let peeled_hyginus = peel_raw_source("unit.fab", hyginus_src).expect("peel hyginus");

    // Frontmatter selects hyginus over default Balbus.
    let default_session = Session::new(Config::default());
    let mut diags = Vec::new();
    assert_eq!(
        resolve_peeled_edition(&default_session, &peeled_hyginus, "unit.fab", &mut diags),
        Ok(Edition::Hyginus)
    );
    assert!(diags.is_empty());

    // Non-explicit session edition (e.g. manifest) yields to frontmatter.
    let balbus_src = "+++\nedition = \"balbus\"\n+++\n\nfunctio main() {}\n";
    let peeled_balbus = peel_raw_source("unit.fab", balbus_src).expect("peel balbus");
    let manifest_hyginus = Session::new(Config::default().with_edition(Edition::Hyginus));
    assert_eq!(
        resolve_peeled_edition(&manifest_hyginus, &peeled_balbus, "unit.fab", &mut diags),
        Ok(Edition::Balbus)
    );
    assert!(diags.is_empty());

    // Explicit session edition (CLI `--edition`) overrides frontmatter.
    let explicit_balbus = Session::new(Config::default().with_explicit_edition(Edition::Balbus));
    assert_eq!(
        resolve_peeled_edition(&explicit_balbus, &peeled_hyginus, "unit.fab", &mut diags),
        Ok(Edition::Balbus)
    );
    assert!(diags.is_empty());

    // Unknown string frontmatter edition emits PackageEditionUnsupported.
    let bad_src = "+++\nedition = \"2026\"\n+++\n\nfunctio main() {}\n";
    let peeled_bad = peel_raw_source("unit.fab", bad_src).expect("peel bad");
    let mut bad_diags = Vec::new();
    assert!(resolve_peeled_edition(&default_session, &peeled_bad, "unit.fab", &mut bad_diags).is_err());
    let diag = bad_diags
        .first()
        .expect("PackageEditionUnsupported diagnostic");
    assert_eq!(diag.diagnostic_id, Some(DiagnosticId::PackageEditionUnsupported));
    assert!(
        diag.args
            .iter()
            .any(|arg| arg.name == "edition" && arg.value == "2026")
    );
    assert!(
        diag.args
            .iter()
            .any(|arg| arg.name == "accepted" && arg.value == Edition::accepted_names())
    );

    // Non-string frontmatter edition emits PackageEditionUnsupported.
    let int_src = "+++\nedition = 2026\n+++\n\nfunctio main() {}\n";
    let peeled_int = peel_raw_source("unit.fab", int_src).expect("peel int");
    let mut int_diags = Vec::new();
    assert!(resolve_peeled_edition(&default_session, &peeled_int, "unit.fab", &mut int_diags).is_err());
    let diag = int_diags
        .first()
        .expect("PackageEditionUnsupported diagnostic");
    assert_eq!(diag.diagnostic_id, Some(DiagnosticId::PackageEditionUnsupported));

    // Invalid frontmatter edition is still diagnosed even when explicit CLI `--edition` is set.
    let mut explicit_bad_diags = Vec::new();
    assert!(resolve_peeled_edition(&explicit_balbus, &peeled_bad, "unit.fab", &mut explicit_bad_diags).is_err());
    let diag = explicit_bad_diags
        .first()
        .expect("PackageEditionUnsupported diagnostic");
    assert_eq!(diag.diagnostic_id, Some(DiagnosticId::PackageEditionUnsupported));
}

#[test]
fn edition_flows_end_to_end_through_lex_parse_semantic_and_driver() {
    use crate::diagnostics::Edition;
    use crate::driver::{AnalyzeRequest, Session, analyze_source};
    use crate::lexer::{LexOptions, Lexer, lex_with_options};
    use crate::parser::{ParseOptions, parse_with_options};
    use crate::semantic::{PassConfig, analyze};

    let body = "functio id(signatus x) → signatus { redde x }\n";

    // 1. Lexer carries the configured Edition.
    let lexer = Lexer::new(body).with_edition(Edition::Hyginus);
    assert_eq!(lexer.edition(), Edition::Hyginus);
    let lex_result = lex_with_options(body, None, LexOptions { edition: Edition::Hyginus });
    assert!(lex_result.success(), "lex errors: {:?}", lex_result.errors);

    // 2. Parser accepts ParseOptions carrying Edition.
    let mut parse_result = parse_with_options(
        lex_result,
        ParseOptions { allow_bodyless_functions: false, edition: Edition::Hyginus },
    );
    assert!(parse_result.success(), "parse errors: {:?}", parse_result.errors);

    // 3. Semantic analysis runs with PassConfig carrying Edition.
    let pass_config = PassConfig { edition: Edition::Hyginus, ..PassConfig::base() };
    assert_eq!(pass_config.edition, Edition::Hyginus);
    let program = parse_result.program.expect("parsed program");
    let sem_result = analyze(&program, &pass_config, &mut parse_result.interner);
    assert!(sem_result.success(), "semantic diagnostics: {:?}", sem_result.diagnostics);

    // 4. Full driver `analyze_source` resolves frontmatter `edition = "hyginus"` end-to-end
    //    (exercising the checked-in corpus/behavior/edition accept case).
    let hyginus_src = include_str!("../../../../corpus/behavior/edition/frontmatter-hyginus-accepted/main.fab");
    let default_session = Session::new(Config::default());
    let analyzed = analyze_source(
        &default_session,
        "corpus/behavior/edition/frontmatter-hyginus-accepted/main.fab",
        hyginus_src,
        AnalyzeRequest::default(),
    )
    .expect("hyginus corpus case should analyze cleanly");
    assert!(
        !analyzed
            .diagnostics
            .iter()
            .any(crate::diagnostics::Diagnostic::is_error)
    );

    // 5. Full driver rejects invalid frontmatter edition (the checked-in corpus reject case)
    //    even under explicit CLI `--edition`.
    let bad_src = include_str!("../../../../corpus/behavior/edition/frontmatter-unknown-edition-rejected/main.fab");
    let explicit_session = Session::new(Config::default().with_explicit_edition(Edition::Balbus));
    let err_diags = match analyze_source(
        &explicit_session,
        "corpus/behavior/edition/frontmatter-unknown-edition-rejected/main.fab",
        bad_src,
        AnalyzeRequest::default(),
    ) {
        Ok(_) => panic!("invalid frontmatter edition must fail even under explicit CLI edition"),
        Err(diagnostics) => diagnostics,
    };
    assert!(
        err_diags
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::PackageEditionUnsupported)),
        "expected PackageEditionUnsupported, got: {err_diags:?}"
    );
}

#[test]
fn frontmatter_faber_version_constraints_are_enforced_before_lexing() {
    use crate::driver::{AnalyzeRequest, Session, analyze_source};

    let session_134 = Session::new(Config::default().with_faber_version("1.34.0"));
    let session_no_version = Session::new(Config::default());

    // Satisfied exact, minimum (`‥ ∞`), half-open (`‥`), and inclusive (`…`) constraints pass.
    for constraint in [
        "1.34.0",
        "1.34.0 ‥ ∞",
        "1.34.0 … ∞",
        "1.34.0 ‥ 2.0.0",
        "1.30.0 … 1.34.0",
    ] {
        let src = format!("+++ toml\nlocale = \"en\"\nfaber = \"{constraint}\"\n\n+++ faber\nmain {{}}\n");
        let analyzed = analyze_source(&session_134, "unit.fab", &src, AnalyzeRequest::default())
            .unwrap_or_else(|diags| panic!("expected `{constraint}` to pass on 1.34.0, got: {diags:?}"));
        assert!(
            !analyzed
                .diagnostics
                .iter()
                .any(crate::diagnostics::Diagnostic::is_error),
            "{constraint}: {:?}",
            analyzed.diagnostics
        );
    }

    // Unsatisfied constraints fail closed with E1892 BEFORE lexing (even on future syntax).
    for (constraint, expected_req) in [
        ("1.35.0", "1.35.0"),
        ("1.35.0 ‥ ∞", "1.35.0 ‥ ∞"),
        ("1.0.0 ‥ 1.34.0", "1.0.0 ‥ 1.34.0"),
        ("1.0.0 … 1.33.9", "1.0.0 … 1.33.9"),
    ] {
        let src = format!("+++ toml\nlocale = \"en\"\nfaber = \"{constraint}\"\n\n+++ faber\n@@future_syntax@@\n");
        let diags = match analyze_source(&session_134, "future.fab", &src, AnalyzeRequest::default()) {
            Ok(_) => panic!("expected `{constraint}` to fail on 1.34.0"),
            Err(diags) => diags,
        };
        let diag = diags
            .first()
            .expect("FrontmatterFaberVersionUnsupported diagnostic");
        assert_eq!(diag.diagnostic_id, Some(DiagnosticId::FrontmatterFaberVersionUnsupported));
        assert!(
            diag.args
                .iter()
                .any(|arg| arg.name == "required" && arg.value == expected_req),
            "{constraint}: {:?}",
            diag.args
        );
        assert!(
            diag.args
                .iter()
                .any(|arg| arg.name == "actual" && arg.value == "1.34.0"),
            "{constraint}: {:?}",
            diag.args
        );
    }

    // Malformed and non-string `faber` values fail closed with E1891 even without a configured version.
    for (raw_toml, expected_val) in [
        ("faber = \"1.34.0..2.0.0\"", "1.34.0..2.0.0"),
        ("faber = \"2.0.0 ‥ 1.0.0\"", "2.0.0 ‥ 1.0.0"),
        ("faber = 134", "<non-string>"),
    ] {
        let src = format!("+++ toml\nlocale = \"en\"\n{raw_toml}\n\n+++ faber\nmain {{}}\n");
        let diags = match analyze_source(&session_no_version, "bad.fab", &src, AnalyzeRequest::default()) {
            Ok(_) => panic!("expected `{raw_toml}` to fail"),
            Err(diags) => diags,
        };
        let diag = diags
            .first()
            .expect("FrontmatterFaberVersionInvalid diagnostic");
        assert_eq!(diag.diagnostic_id, Some(DiagnosticId::FrontmatterFaberVersionInvalid));
        assert!(
            diag.args
                .iter()
                .any(|arg| arg.name == "value" && arg.value == expected_val),
            "{raw_toml}: {:?}",
            diag.args
        );
    }

    // `services::check` enforces the same diagnostics.
    let check_fail = crate::services::check_diagnostics_for_source_with_config(
        "future.fab",
        "+++ toml\nlocale = \"en\"\nfaber = \"2.0.0 ‥ ∞\"\n\n+++ faber\nmain {}\n",
        false,
        None,
        None,
        &session_134.config,
    );
    assert!(!check_fail.success);
    assert_eq!(
        check_fail.diagnostics.first().and_then(|d| d.diagnostic_id),
        Some(DiagnosticId::FrontmatterFaberVersionUnsupported)
    );
}

fn check_codes(result: &crate::services::CheckDiagnosticsResult) -> Vec<&str> {
    result
        .diagnostics
        .iter()
        .map(|d| d.effective_code().unwrap_or(""))
        .collect()
}

/// `check - --locale la` on untagged stdin: the reader was chosen on purpose, so
/// the failed check reports the Latin type error and no W0002 advice to pass the
/// flag the caller already passed. Without that override the same source still
/// gets the W0002 reading ahead of the default-English errors.
#[test]
fn check_w0002_advisory_respects_explicit_session_reader() {
    const SOURCE: &str = "incipit {\n    sit signatus x ← \"a\"\n}\n";

    let explicit = Config::default()
        .with_target(Target::HirRust)
        .with_resolved_locale_pack(crate::locale::latin_locale_pack());
    let ok = crate::services::check_diagnostics_for_source_with_config(
        "<stdin>",
        "incipit {\n}\n",
        false,
        None,
        None,
        &explicit,
    );
    assert!(ok.success, "valid latin stdin must check: {:?}", ok.diagnostics);
    let bad =
        crate::services::check_diagnostics_for_source_with_config("<stdin>", SOURCE, false, None, None, &explicit);
    assert!(!bad.success);
    let codes = check_codes(&bad);
    assert!(codes.contains(&"E0900"), "{:?}", bad.diagnostics);
    assert!(!codes.contains(&"W0002"), "no W0002 under an explicit reader: {codes:?}");

    let default = Config::default().with_target(Target::HirRust);
    let untagged =
        crate::services::check_diagnostics_for_source_with_config("<stdin>", SOURCE, false, None, None, &default);
    assert!(!untagged.success);
    let codes = check_codes(&untagged);
    assert_eq!(codes.first().copied(), Some("W0002"), "{:?}", untagged.diagnostics);
    // The default English read hides the type error behind wrong-locale errors,
    // which is the reading the advisory points at.
    assert!(codes.contains(&"E0411"), "{:?}", untagged.diagnostics);
}

#[test]
fn check_w0002_help_recommends_multisection_frontmatter_across_all_packs() {
    let result = crate::services::check_diagnostics_for_source("<stdin>", "incipit {}", false);
    assert!(!result.success, "diagnostics: {:?}", result.diagnostics);
    let w0002 = result
        .diagnostics
        .iter()
        .find(|d| d.diagnostic_id == Some(DiagnosticId::SourceReadsAsOtherLocale))
        .unwrap_or_else(|| panic!("expected W0002 for untagged Latin source: {:?}", result.diagnostics));
    assert_eq!(w0002.effective_code(), Some("W0002"));
    assert_eq!(
        w0002
            .args
            .iter()
            .find(|a| a.name == "detected")
            .map(|a| a.value.as_str()),
        Some("la")
    );

    let locales = crate::locale::installed_locale_registry().all_ids();
    assert_eq!(locales.len(), 13, "expected all 13 installed locale packs");
    for locale in locales {
        let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale))
            .unwrap_or_else(|err| panic!("failed to load {locale} pack: {err}"));
        let rendered = pack
            .render_diagnostic_text(w0002)
            .unwrap_or_else(|err| panic!("{locale}: render_diagnostic_text failed: {err}"))
            .unwrap_or_else(|| panic!("{locale}: missing W0002 template"));
        assert!(!rendered.message.contains("locale pack missing row"), "{locale}: {rendered:?}");
        let help = rendered
            .help
            .as_deref()
            .unwrap_or_else(|| panic!("{locale}: missing W0002 help"));
        assert!(
            help.contains("`+++ toml` / `locale = \"la\"` / `+++ faber`"),
            "{locale}: W0002 help must recommend multi-section frontmatter: {help}"
        );
        assert!(
            help.contains("`--locale la`"),
            "{locale}: W0002 help must mention --locale flag: {help}"
        );
        assert!(
            !help.contains("+++ locale =") && !help.contains("\" +++"),
            "{locale}: W0002 help must not recommend retired single-line frontmatter: {help}"
        );

        let expanded = crate::diagnostics::render_expanded_with_pack(w0002, &pack)
            .unwrap_or_else(|err| panic!("{locale}: render_expanded_with_pack failed: {err}"));
        assert!(
            expanded.contains("warning[W0002]"),
            "{locale}: expanded output missing W0002 header:\n{expanded}"
        );
        assert!(
            expanded.contains("`+++ toml` / `locale = \"la\"` / `+++ faber`"),
            "{locale}: expanded output missing updated frontmatter hint:\n{expanded}"
        );
        assert!(
            !expanded.contains("+++ locale ="),
            "{locale}: expanded output contains retired frontmatter:\n{expanded}"
        );
    }
}
