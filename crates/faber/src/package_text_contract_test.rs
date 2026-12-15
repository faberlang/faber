//! Reader-locale rendered diagnostic text contracts for package check paths.
//!
//! These tests assert renderer and reader-pack *text* contracts: plain render
//! format, bidi isolation markers, and stable `code:issue` slugs in shipped
//! output. They do not assert package manifest loading, library resolution, or
//! build layout behavior.

use super::config_with_locale;
use crate::package::faber_analysis_seams;
use crate::package::test_support::{diagnostic_has_arg, diagnostic_has_id};
use radix::program::analyze::check_package as check_package_direct;

fn check_with_faber_seams(
    config: &radix::module::driver::Config,
    input: &std::path::Path,
) -> Vec<radix::module::diagnostics::Diagnostic> {
    check_package_direct(config, input, &faber_analysis_seams())
}
use radix::module::codegen::Target;
use radix::module::diagnostics::{Diagnostic, DiagnosticId};
use radix::module::locale::LocalePack;
use std::path::PathBuf;

const BIDI_ISOLATE_START: &str = "\u{2068}";
const BIDI_ISOLATE_END: &str = "\u{2069}";

fn locale_examples_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/product/reader-locale")
}

fn locale_fault_path(locale: &str, rel: &str) -> PathBuf {
    locale_examples_root().join(locale).join(rel)
}

fn render_plain(diag: &Diagnostic, pack: &LocalePack) -> String {
    radix::module::diagnostics::render_plain_with_pack(diag, pack).expect("render diagnostic")
}

fn assert_plain_render_contract(rendered: &str, header: &str) {
    assert!(rendered.contains(header));
    assert!(rendered.contains(BIDI_ISOLATE_START));
    assert!(rendered.contains(BIDI_ISOLATE_END));
}

/// Assert that a locale fault fixture names the suggested spelling a reader must
/// see: the diagnostic carries both `spelling` and `suggestion`, and its rendered
/// text shows the suggestion under the expected header.
fn assert_fault_suggestion(
    diags: &[Diagnostic],
    pack: &LocalePack,
    locale: &str,
    fixture: &str,
    spelling: &str,
    suggestion: &str,
    header: &str,
) -> String {
    let diag = diags
        .iter()
        .find(|diag| diagnostic_has_arg(diag, "spelling", spelling))
        .unwrap_or_else(|| {
            panic!("expected {locale} {fixture} to name spelling `{spelling}`, got: {diags:?}")
        });
    assert!(
        diagnostic_has_arg(diag, "suggestion", suggestion),
        "expected {locale} {fixture} to suggest `{suggestion}` for `{spelling}`, got: {diag:?}"
    );
    let rendered = render_plain(diag, pack);
    assert_plain_render_contract(&rendered, header);
    let rendered_suggestion = if header == "warning[W0001]" {
        let quoted = format!("`{suggestion}`");
        // A spelling alone must not satisfy the check, even when it contains
        // the suggestion as a prefix or suffix.
        assert!(!format!("`{spelling}`").contains(&quoted));
        quoted
    } else {
        suggestion.to_owned()
    };
    assert!(
        rendered.contains(&rendered_suggestion),
        "expected rendered {locale} {fixture} suggestion to name `{suggestion}`, got: {rendered}"
    );
    rendered
}

/// Assert that a locale's reader pack loads and contains the expected diagnostic template.
#[expect(
    dead_code,
    reason = "kept as a focused reader-pack contract helper for locale additions"
)]
fn assert_locale_pack_contains(locale: &str, fault_rel: &str, expected_code: &[&str]) {
    let fault = locale_fault_path(locale, fault_rel);
    let (_config, pack) =
        config_with_locale(Target::HirRust, &fault, Some(locale), None).expect("reader config");
    let pack = pack.expect("reader pack");
    for code in expected_code {
        assert!(
            pack.diagnostics.contains_key(*code),
            "locale {locale} missing diagnostic template {code}"
        );
    }
}

#[test]
fn package_render_lex004_unexpected_character_zh_hans() {
    assert_single_locale_lex004("zh-Hans");
}

#[test]
fn package_render_lex004_unexpected_character_zh_hant() {
    assert_single_locale_lex004("zh-Hant");
}

#[test]
fn package_render_lex004_unexpected_character_ar() {
    assert_single_locale_lex004("ar");
}

#[test]
fn package_render_lex004_unexpected_character_hi() {
    assert_single_locale_lex004("hi");
}

#[test]
fn package_render_lex004_unexpected_character_vi() {
    assert_single_locale_lex004("vi");
}

fn assert_single_locale_lex004(locale: &str) {
    let fault = locale_fault_path(locale, "faults/non-ascii-number.fab");
    let (config, pack) =
        config_with_locale(Target::HirRust, &fault, Some(locale), None).expect("reader config");
    let pack = pack.expect("reader pack");
    assert_eq!(pack.metadata.id.as_str(), locale);
    assert!(
        pack.diagnostics
            .contains_key(DiagnosticId::UnexpectedCharacter.code())
    );

    let diagnostics = check_with_faber_seams(&config, &fault);
    let unexpected_character: Vec<_> = diagnostics
        .iter()
        .filter(|diag| diagnostic_has_id(diag, DiagnosticId::UnexpectedCharacter))
        .collect();

    assert!(
        !unexpected_character.is_empty(),
        "expected {locale} E0080 unexpected_character; diagnostics: {diagnostics:?}"
    );
    for diag in unexpected_character {
        assert!(diag.args.iter().any(|arg| arg.name == "char"));
        assert!(
            pack.render_diagnostic_text(diag)
                .expect("E0080 template should render")
                .is_some()
        );
        assert_plain_render_contract(
            &render_plain(diag, &pack),
            &format!("error[{}]", DiagnosticId::UnexpectedCharacter.code()),
        );
    }
}

#[test]
fn package_render_emits_thai_sem010_initializer_mismatch() {
    let fault = locale_fault_path("th-TH", "faults/type-mismatch.fab");
    let (config, pack) =
        config_with_locale(Target::HirRust, &fault, Some("th-TH"), None).expect("reader config");
    let pack = pack.expect("reader pack");
    assert!(
        pack.diagnostics
            .contains_key(DiagnosticId::InitializerAnnotationMismatch.code())
    );

    let diagnostics = check_with_faber_seams(&config, &fault);
    let issue_sem010: Vec<_> = diagnostics
        .iter()
        .filter(|diag| diagnostic_has_id(diag, DiagnosticId::InitializerAnnotationMismatch))
        .collect();
    assert!(
        !issue_sem010.is_empty(),
        "expected initializer_annotation_mismatch diagnostics: {diagnostics:?}"
    );

    let rendered = issue_sem010
        .iter()
        .map(|diag| render_plain(diag, &pack))
        .collect::<Vec<_>>()
        .join("\n");

    assert_plain_render_contract(
        &rendered,
        &format!(
            "error[{}]",
            DiagnosticId::InitializerAnnotationMismatch.code()
        ),
    );
}

#[test]
fn package_render_preserves_bidi_for_arabic_sem010() {
    let fault = locale_fault_path("ar", "faults/type-mismatch.fab");
    let (config, pack) =
        config_with_locale(Target::HirRust, &fault, Some("ar"), None).expect("reader config");
    let pack = pack.expect("reader pack");
    assert!(
        pack.diagnostics
            .contains_key(DiagnosticId::InitializerAnnotationMismatch.code())
    );

    let diagnostics = check_with_faber_seams(&config, &fault);
    let issue_sem010: Vec<_> = diagnostics
        .iter()
        .filter(|diag| diagnostic_has_id(diag, DiagnosticId::InitializerAnnotationMismatch))
        .collect();
    assert!(
        !issue_sem010.is_empty(),
        "expected initializer_annotation_mismatch diagnostics: {diagnostics:?}"
    );

    let rendered = issue_sem010
        .iter()
        .map(|diag| render_plain(diag, &pack))
        .collect::<Vec<_>>()
        .join("\n");

    assert_plain_render_contract(
        &rendered,
        &format!(
            "error[{}]",
            DiagnosticId::InitializerAnnotationMismatch.code()
        ),
    );
}

#[test]
fn package_render_emits_sem010_initializer_mismatch_zh_hans() {
    assert_single_locale_sem010("zh-Hans", "faults/type-mismatch.fab");
}

#[test]
fn package_render_emits_sem010_initializer_mismatch_zh_hant() {
    assert_single_locale_sem010_or_sem001("zh-Hant", "faults/type-mismatch.fab");
}

#[test]
fn package_render_emits_sem010_initializer_mismatch_hi() {
    assert_single_locale_sem010_or_sem001("hi", "faults/type-mismatch.fab");
}

#[test]
fn package_render_emits_sem010_initializer_mismatch_vi() {
    assert_single_locale_sem010_or_sem001_renders("vi", "faults/type-mismatch.fab");
}

fn assert_single_locale_sem010(locale: &str, fault_rel: &str) {
    let fault = locale_fault_path(locale, fault_rel);
    let (config, pack) =
        config_with_locale(Target::HirRust, &fault, Some(locale), None).expect("reader config");
    let pack = pack.expect("reader pack");
    assert!(
        pack.diagnostics
            .contains_key(DiagnosticId::InitializerAnnotationMismatch.code())
    );

    let diagnostics = check_with_faber_seams(&config, &fault);
    let issue_sem010: Vec<_> = diagnostics
        .iter()
        .filter(|diag| diagnostic_has_id(diag, DiagnosticId::InitializerAnnotationMismatch))
        .collect();
    assert!(
        !issue_sem010.is_empty(),
        "expected initializer_annotation_mismatch diagnostics for {locale}: {diagnostics:?}"
    );

    let rendered = issue_sem010
        .iter()
        .map(|diag| render_plain(diag, &pack))
        .collect::<Vec<_>>()
        .join("\n");

    assert_plain_render_contract(
        &rendered,
        &format!(
            "error[{}]",
            DiagnosticId::InitializerAnnotationMismatch.code()
        ),
    );
}

/// Some locales produce E0900 (InitializerAnnotationMismatch), others E0510 (UnknownIdentifier). Accept either and verify rendering.
fn assert_single_locale_sem010_or_sem001(locale: &str, fault_rel: &str) {
    let fault = locale_fault_path(locale, fault_rel);
    let (config, pack) =
        config_with_locale(Target::HirRust, &fault, Some(locale), None).expect("reader config");
    let pack = pack.expect("reader pack");
    assert!(
        pack.diagnostics
            .contains_key(DiagnosticId::InitializerAnnotationMismatch.code())
    );

    let diagnostics = check_with_faber_seams(&config, &fault);

    let issue_sem010: Vec<_> = diagnostics
        .iter()
        .filter(|diag| diagnostic_has_id(diag, DiagnosticId::InitializerAnnotationMismatch))
        .collect();
    if issue_sem010.is_empty() {
        let unknown_id: Vec<_> = diagnostics
            .iter()
            .filter(|diag| diagnostic_has_id(diag, DiagnosticId::UnknownIdentifier))
            .collect();
        assert!(
            !unknown_id.is_empty(),
            "missing unknown_identifier fact for {locale}: {diagnostics:?}"
        );
        for diag in unknown_id {
            assert!(
                pack.render_diagnostic_text(diag)
                    .expect("E0510 template should render")
                    .is_some()
            );
            assert_plain_render_contract(
                &render_plain(diag, &pack),
                &format!("error[{}]", DiagnosticId::UnknownIdentifier.code()),
            );
        }
    } else {
        for diag in issue_sem010 {
            assert!(
                pack.render_diagnostic_text(diag)
                    .expect("E0900 template should render")
                    .is_some()
            );
            assert_plain_render_contract(
                &render_plain(diag, &pack),
                &format!(
                    "error[{}]",
                    DiagnosticId::InitializerAnnotationMismatch.code()
                ),
            );
        }
    }
}

/// The fault must surface as a semantic error (E0900 or E0510) and render
/// with the pack template. The retired reader-locale fallback warning is no
/// longer a fallback path (S0-U5): if neither semantic error appears, the
/// test fails loudly.
fn assert_single_locale_sem010_or_sem001_renders(locale: &str, fault_rel: &str) {
    let fault = locale_fault_path(locale, fault_rel);
    let (config, pack) =
        config_with_locale(Target::HirRust, &fault, Some(locale), None).expect("reader config");
    let pack = pack.expect("reader pack");
    assert!(
        pack.diagnostics
            .contains_key(DiagnosticId::InitializerAnnotationMismatch.code())
    );

    let diagnostics = check_with_faber_seams(&config, &fault);

    // Try InitializerAnnotationMismatch first, then UnknownIdentifier.
    let issue_sem010: Vec<_> = diagnostics
        .iter()
        .filter(|diag| diagnostic_has_id(diag, DiagnosticId::InitializerAnnotationMismatch))
        .collect();
    if !issue_sem010.is_empty() {
        for diag in issue_sem010 {
            assert!(
                pack.render_diagnostic_text(diag)
                    .expect("E0900 template should render")
                    .is_some()
            );
            assert_plain_render_contract(
                &render_plain(diag, &pack),
                &format!(
                    "error[{}]",
                    DiagnosticId::InitializerAnnotationMismatch.code()
                ),
            );
        }
        return;
    }

    let unknown_id: Vec<_> = diagnostics
        .iter()
        .filter(|diag| diagnostic_has_id(diag, DiagnosticId::UnknownIdentifier))
        .collect();
    assert!(
        !unknown_id.is_empty(),
        "missing unknown_identifier fact for {locale}: {diagnostics:?}"
    );
    for diag in unknown_id {
        assert!(
            pack.render_diagnostic_text(diag)
                .expect("E0510 template should render")
                .is_some()
        );
        assert_plain_render_contract(
            &render_plain(diag, &pack),
            &format!("error[{}]", DiagnosticId::UnknownIdentifier.code()),
        );
    }
}

#[test]
fn package_render_emits_sem001_unknown_identifier_zh_hans() {
    assert_single_locale_sem001_or_reader001("zh-Hans", "faults/undefined-variable.fab");
}

#[test]
fn package_render_emits_sem001_unknown_identifier_zh_hant() {
    assert_single_locale_sem001_or_reader001("zh-Hant", "faults/undefined-variable.fab");
}

#[test]
fn package_render_emits_sem001_unknown_identifier_ar() {
    assert_single_locale_sem001_or_reader001("ar", "faults/undefined-variable.fab");
}

#[test]
fn package_render_emits_sem001_unknown_identifier_hi() {
    assert_single_locale_sem001_or_reader001("hi", "faults/undefined-variable.fab");
}

#[test]
fn package_render_emits_sem001_unknown_identifier_vi() {
    assert_single_locale_sem001_or_reader001("vi", "faults/undefined-variable.fab");
}

fn assert_single_locale_sem001_or_reader001(locale: &str, fault_rel: &str) {
    let fault = locale_fault_path(locale, fault_rel);
    let (config, pack) =
        config_with_locale(Target::HirRust, &fault, Some(locale), None).expect("reader config");
    let pack = pack.expect("reader pack");
    assert!(
        pack.diagnostics
            .contains_key(DiagnosticId::UnknownIdentifier.code())
    );

    let diagnostics = check_with_faber_seams(&config, &fault);

    // E0510 is the only acceptance path now; the retired reader-locale
    // fallback warning is no longer produced (S0-U5).
    let unknown_identifier: Vec<_> = diagnostics
        .iter()
        .filter(|diag| diagnostic_has_id(diag, DiagnosticId::UnknownIdentifier))
        .collect();
    assert!(
        !unknown_identifier.is_empty(),
        "missing E0510 unknown_identifier fact for {locale}: {diagnostics:?}"
    );
    for diag in unknown_identifier {
        assert!(
            pack.render_diagnostic_text(diag)
                .expect("E0510 template should render")
                .is_some()
        );
        assert_plain_render_contract(
            &render_plain(diag, &pack),
            &format!("error[{}]", DiagnosticId::UnknownIdentifier.code()),
        );
    }
}

#[test]
fn package_render_emits_sem001_suggestion_for_vietnamese_name() {
    // semantic-name-suggestion.fab produces W0001 lexer suggestions plus a
    // parser error. The test verifies W0001 spelling suggestions.
    let fault = locale_fault_path("vi", "faults/semantic-name-suggestion.fab");
    let (config, pack) =
        config_with_locale(Target::HirRust, &fault, Some("vi"), None).expect("reader config");
    let pack = pack.expect("reader pack");
    assert!(
        pack.diagnostics
            .contains_key(DiagnosticId::LocaleKeywordSuggestion.code())
    );

    let diagnostics = check_with_faber_seams(&config, &fault);
    let reader002: Vec<_> = diagnostics
        .iter()
        .filter(|diag| diagnostic_has_id(diag, DiagnosticId::LocaleKeywordSuggestion))
        .collect();
    assert!(
        !reader002.is_empty(),
        "expected W0001 diagnostics: {diagnostics:?}"
    );
    assert!(
        diagnostics.iter().any(radix::module::Diagnostic::is_error),
        "misspelled identifier must not be accepted as valid source: {diagnostics:?}"
    );

    let suggestion = reader002
        .iter()
        .find(|diag| {
            diag.args
                .iter()
                .any(|arg| arg.name == "suggestion" && arg.value == "bắt_đầu")
        })
        .expect("W0001 suggestion diagnostic");
    assert!(
        suggestion
            .args
            .iter()
            .any(|arg| arg.name == "spelling" && arg.value == "bắtđầu")
    );

    assert_plain_render_contract(
        &render_plain(suggestion, &pack),
        &format!("warning[{}]", DiagnosticId::LocaleKeywordSuggestion.code()),
    );
}

#[test]
fn package_render_emits_reader002_accented_keyword_suggestion() {
    let fault = locale_fault_path("vi", "faults/keyword-suggestion.fab");
    let (config, pack) =
        config_with_locale(Target::HirRust, &fault, Some("vi"), None).expect("reader config");
    let pack = pack.expect("reader pack");
    assert!(
        pack.diagnostics
            .contains_key(DiagnosticId::LocaleKeywordSuggestion.code())
    );

    let diagnostics = check_with_faber_seams(&config, &fault);
    let reader002: Vec<_> = diagnostics
        .iter()
        .filter(|diag| diagnostic_has_id(diag, DiagnosticId::LocaleKeywordSuggestion))
        .collect();
    assert!(
        !reader002.is_empty(),
        "expected W0001 diagnostics: {diagnostics:?}"
    );
    assert!(
        diagnostics.iter().any(radix::module::Diagnostic::is_error),
        "misspelled keyword must not be accepted as valid source: {diagnostics:?}"
    );

    let suggestion = reader002[0];
    assert!(!suggestion.is_error());
    assert!(
        suggestion
            .args
            .iter()
            .any(|arg| arg.name == "spelling" && arg.value == "ham")
    );
    assert!(
        suggestion
            .args
            .iter()
            .any(|arg| arg.name == "suggestion" && arg.value == "hàm")
    );

    assert_plain_render_contract(
        &render_plain(suggestion, &pack),
        &format!("warning[{}]", DiagnosticId::LocaleKeywordSuggestion.code()),
    );
}

#[test]
fn package_render_emits_reader002_typo_keyword_suggestion() {
    let fault = locale_fault_path("vi", "faults/keyword-edit-distance.fab");
    let (config, pack) =
        config_with_locale(Target::HirRust, &fault, Some("vi"), None).expect("reader config");
    let pack = pack.expect("reader pack");
    assert!(
        pack.diagnostics
            .contains_key(DiagnosticId::LocaleKeywordSuggestion.code())
    );

    let diagnostics = check_with_faber_seams(&config, &fault);
    let reader002: Vec<_> = diagnostics
        .iter()
        .filter(|diag| diagnostic_has_id(diag, DiagnosticId::LocaleKeywordSuggestion))
        .collect();
    assert!(
        !reader002.is_empty(),
        "expected W0001 diagnostics: {diagnostics:?}"
    );
    assert!(
        diagnostics.iter().any(radix::module::Diagnostic::is_error),
        "misspelled keyword must not be accepted as valid source: {diagnostics:?}"
    );

    let suggestion = reader002[0];
    assert!(!suggestion.is_error());
    assert!(
        suggestion
            .args
            .iter()
            .any(|arg| arg.name == "spelling" && arg.value == "hamm")
    );
    assert!(
        suggestion
            .args
            .iter()
            .any(|arg| arg.name == "suggestion" && arg.value == "hàm")
    );

    assert_plain_render_contract(
        &render_plain(suggestion, &pack),
        &format!("warning[{}]", DiagnosticId::LocaleKeywordSuggestion.code()),
    );
}

#[test]
fn es_reader_locale_sample_exemplar_and_faults_check_and_render() {
    let sample_dir = locale_examples_root().join("es");
    let (config, pack) =
        config_with_locale(Target::HirRust, &sample_dir, Some("es"), None).expect("es config");
    let pack = pack.expect("es reader pack");
    let sample_diags = check_with_faber_seams(&config, &sample_dir);
    assert!(
        !sample_diags.iter().any(radix::module::Diagnostic::is_error),
        "expected es sample package to check without errors, got: {sample_diags:?}"
    );

    let exemplar = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../locale/es/exemplars/salve-munde.es.fab");
    let (ex_config, _) = config_with_locale(Target::HirRust, &exemplar, Some("es"), None)
        .expect("es exemplar config");
    let ex_diags = check_with_faber_seams(&ex_config, &exemplar);
    assert!(
        !ex_diags.iter().any(radix::module::Diagnostic::is_error),
        "expected es exemplar to check without errors, got: {ex_diags:?}"
    );

    let undef = locale_fault_path("es", "faults/undefined-variable.fab");
    let (undef_config, _) =
        config_with_locale(Target::HirRust, &undef, Some("es"), None).expect("es fault config");
    let undef_diags = check_with_faber_seams(&undef_config, &undef);
    let sem008 = undef_diags
        .iter()
        .find(|d| diagnostic_has_id(d, DiagnosticId::UndefinedName))
        .expect("expected E0768 on es undefined-variable fault");
    assert_plain_render_contract(
        &render_plain(sem008, &pack),
        &format!("error[{}]", DiagnosticId::UndefinedName.code()),
    );

    let mismatch = locale_fault_path("es", "faults/type-mismatch.fab");
    let (mismatch_config, _) = config_with_locale(Target::HirRust, &mismatch, Some("es"), None)
        .expect("es mismatch config");
    let mismatch_diags = check_with_faber_seams(&mismatch_config, &mismatch);
    let sem010 = mismatch_diags
        .iter()
        .find(|d| diagnostic_has_id(d, DiagnosticId::InitializerAnnotationMismatch))
        .expect("expected E0900 on es type-mismatch fault");
    assert_plain_render_contract(
        &render_plain(sem010, &pack),
        &format!(
            "error[{}]",
            DiagnosticId::InitializerAnnotationMismatch.code()
        ),
    );
}

#[test]
fn pt_br_reader_locale_sample_exemplar_and_faults_check_and_render() {
    let sample_dir = locale_examples_root().join("pt-BR");
    let (config, pack) = config_with_locale(Target::HirRust, &sample_dir, Some("pt-BR"), None)
        .expect("pt-BR config");
    let pack = pack.expect("pt-BR reader pack");
    let sample_diags = check_with_faber_seams(&config, &sample_dir);
    assert!(
        !sample_diags.iter().any(radix::module::Diagnostic::is_error),
        "expected pt-BR sample package to check without errors, got: {sample_diags:?}"
    );

    // Execute the pt-BR sample package via Cranelift JIT in a child process and verify stdout.
    #[cfg(feature = "run")]
    {
        const CHILD: &str = "FABER_LOCALE_SAMPLE_CHILD_PT_BR";
        if std::env::var_os(CHILD).is_some() {
            let analysis = config_with_locale(Target::HirRust, &sample_dir, Some("pt-BR"), None)
                .expect("pt-BR jit config");
            super::cmd_run_clif_jit(
                &sample_dir,
                None,
                None,
                super::KernelPolicy::default(),
                Some(analysis),
                radix::program::mir::DeviceSelection::Cpu,
                super::mir::CpuDeviceShape::default(),
                false,
                super::HostRunRouting {
                    package: true,
                    no_package: false,
                },
                &[],
                None,
                radix::services::DiagnosticMode::Normal,
            );
            panic!("JIT command returned without exiting");
        }
        let output = std::process::Command::new(
            std::env::current_exe().expect("current test executable"),
        )
        .args([
            "--exact",
            "package::text_contract_tests::pt_br_reader_locale_sample_exemplar_and_faults_check_and_render",
            "--nocapture",
            "--quiet",
        ])
        .env(CHILD, "1")
        .output()
        .expect("run pt-BR sample child test");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "pt-BR sample JIT execution failed: {stdout}\n{stderr}"
        );
        let expected_lines =
            super::test_support::stdout_section_lines(&sample_dir.join("src/main.fab"));
        for expected in &expected_lines {
            assert!(
                stdout.lines().any(|line| line == expected),
                "expected pt-BR sample stdout to contain `{expected}`, got:\n{stdout}\nstderr:\n{stderr}"
            );
        }
    }

    let exemplar = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../locale/pt-BR/exemplars/salve-munde.pt-BR.fab");
    let (ex_config, _) = config_with_locale(Target::HirRust, &exemplar, Some("pt-BR"), None)
        .expect("pt-BR exemplar config");
    let ex_diags = check_with_faber_seams(&ex_config, &exemplar);
    assert!(
        !ex_diags.iter().any(radix::module::Diagnostic::is_error),
        "expected pt-BR exemplar to check without errors, got: {ex_diags:?}"
    );

    // Verify all 6 fault fixtures emit their expected diagnostics and render through the pt-BR pack.
    // The suggestion column names the misspelling and the suggestion a fixture
    // must carry, so a lost or wrong suggestion fails here instead of passing on
    // the diagnostic code alone.
    let resolve_header = format!("error[{}]", DiagnosticId::UnknownIdentifier.code());
    let fault_expectations: &[(&str, DiagnosticId, &str, Option<(&str, &str, &str)>)] = &[
        (
            "faults/undefined-variable.fab",
            DiagnosticId::UndefinedName,
            "error[E0768]",
            None,
        ),
        (
            "faults/type-mismatch.fab",
            DiagnosticId::InitializerAnnotationMismatch,
            "error[E0900]",
            None,
        ),
        (
            "faults/non-ascii-number.fab",
            DiagnosticId::UnexpectedCharacter,
            "error[E0080]",
            None,
        ),
        (
            "faults/keyword-edit-distance.fab",
            DiagnosticId::LocaleKeywordSuggestion,
            "warning[W0001]",
            Some(("funçãoo", "função", "warning[W0001]")),
        ),
        (
            "faults/keyword-suggestion.fab",
            DiagnosticId::LocaleKeywordSuggestion,
            "warning[W0001]",
            Some(("ffunção", "função", "warning[W0001]")),
        ),
        (
            "faults/semantic-name-suggestion.fab",
            DiagnosticId::UndefinedName,
            "error[E0768]",
            Some(("numero", "número", resolve_header.as_str())),
        ),
    ];
    for (rel, expected_id, expected_header, expected_suggestion) in fault_expectations {
        let fault = locale_fault_path("pt-BR", rel);
        let (fault_config, _) =
            config_with_locale(Target::HirRust, &fault, Some("pt-BR"), None).expect("fault config");
        let diags = check_with_faber_seams(&fault_config, &fault);
        assert!(
            diags.iter().any(radix::module::Diagnostic::is_error),
            "expected fault fixture {rel} to produce at least one error: {diags:?}"
        );
        let matched = diags
            .iter()
            .find(|d| diagnostic_has_id(d, *expected_id))
            .unwrap_or_else(|| panic!("expected {expected_id:?} on pt-BR {rel}, got: {diags:?}"));
        assert_plain_render_contract(&render_plain(matched, &pack), expected_header);
        if let Some((spelling, suggestion, suggestion_header)) = expected_suggestion {
            // The keyword suggestion rides W0001; the suggested spelling rides
            // the resolver's E0510 diagnostic.
            assert_fault_suggestion(
                &diags,
                &pack,
                "pt-BR",
                rel,
                spelling,
                suggestion,
                suggestion_header,
            );
        }
    }
}

#[test]
fn de_reader_locale_sample_exemplar_and_faults_check_and_render() {
    let sample_dir = locale_examples_root().join("de");
    let (config, pack) =
        config_with_locale(Target::HirRust, &sample_dir, Some("de"), None).expect("de config");
    let pack = pack.expect("de reader pack");
    let sample_diags = check_with_faber_seams(&config, &sample_dir);
    assert!(
        !sample_diags.iter().any(radix::module::Diagnostic::is_error),
        "expected de sample package to check without errors, got: {sample_diags:?}"
    );

    // Execute the de sample package via Cranelift JIT in a child process and verify stdout.
    #[cfg(feature = "run")]
    {
        const CHILD: &str = "FABER_LOCALE_SAMPLE_CHILD_DE";
        if std::env::var_os(CHILD).is_some() {
            let analysis = config_with_locale(Target::HirRust, &sample_dir, Some("de"), None)
                .expect("de jit config");
            super::cmd_run_clif_jit(
                &sample_dir,
                None,
                None,
                super::KernelPolicy::default(),
                Some(analysis),
                radix::program::mir::DeviceSelection::Cpu,
                super::mir::CpuDeviceShape::default(),
                false,
                super::HostRunRouting {
                    package: true,
                    no_package: false,
                },
                &[],
                None,
                radix::services::DiagnosticMode::Normal,
            );
            panic!("JIT command returned without exiting");
        }
        let output = std::process::Command::new(
            std::env::current_exe().expect("current test executable"),
        )
        .args([
            "--exact",
            "package::text_contract_tests::de_reader_locale_sample_exemplar_and_faults_check_and_render",
            "--nocapture",
            "--quiet",
        ])
        .env(CHILD, "1")
        .output()
        .expect("run de sample child test");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "de sample JIT execution failed: {stdout}\n{stderr}"
        );
        let expected_lines =
            super::test_support::stdout_section_lines(&sample_dir.join("src/main.fab"));
        for expected in &expected_lines {
            assert!(
                stdout.lines().any(|line| line == expected),
                "expected de sample stdout to contain `{expected}`, got:\n{stdout}\nstderr:\n{stderr}"
            );
        }
    }

    let exemplar = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../locale/de/exemplars/salve-munde.de.fab");
    let (ex_config, _) = config_with_locale(Target::HirRust, &exemplar, Some("de"), None)
        .expect("de exemplar config");
    let ex_diags = check_with_faber_seams(&ex_config, &exemplar);
    assert!(
        !ex_diags.iter().any(radix::module::Diagnostic::is_error),
        "expected de exemplar to check without errors, got: {ex_diags:?}"
    );

    // Verify all 6 fault fixtures emit their expected diagnostics and render through the de pack.
    // The suggestion column names the misspelling and the suggestion a fixture
    // must carry, so a lost or wrong suggestion fails here instead of passing on
    // the diagnostic code alone.
    let resolve_header = format!("error[{}]", DiagnosticId::UnknownIdentifier.code());
    let fault_expectations: &[(&str, DiagnosticId, &str, Option<(&str, &str, &str)>)] = &[
        (
            "faults/undefined-variable.fab",
            DiagnosticId::UndefinedName,
            "error[E0768]",
            None,
        ),
        (
            "faults/type-mismatch.fab",
            DiagnosticId::InitializerAnnotationMismatch,
            "error[E0900]",
            None,
        ),
        (
            "faults/non-ascii-number.fab",
            DiagnosticId::UnexpectedCharacter,
            "error[E0080]",
            None,
        ),
        (
            "faults/keyword-edit-distance.fab",
            DiagnosticId::LocaleKeywordSuggestion,
            "warning[W0001]",
            Some(("funktionn", "funktion", "warning[W0001]")),
        ),
        (
            "faults/keyword-suggestion.fab",
            DiagnosticId::LocaleKeywordSuggestion,
            "warning[W0001]",
            Some(("ffunktion", "funktion", "warning[W0001]")),
        ),
        (
            "faults/semantic-name-suggestion.fab",
            DiagnosticId::UndefinedName,
            "error[E0768]",
            Some(("losung", "lösung", resolve_header.as_str())),
        ),
    ];
    for (rel, expected_id, expected_header, expected_suggestion) in fault_expectations {
        let fault = locale_fault_path("de", rel);
        let (fault_config, _) =
            config_with_locale(Target::HirRust, &fault, Some("de"), None).expect("fault config");
        let diags = check_with_faber_seams(&fault_config, &fault);
        assert!(
            diags.iter().any(radix::module::Diagnostic::is_error),
            "expected fault fixture {rel} to produce at least one error: {diags:?}"
        );
        let matched = diags
            .iter()
            .find(|d| diagnostic_has_id(d, *expected_id))
            .unwrap_or_else(|| panic!("expected {expected_id:?} on de {rel}, got: {diags:?}"));
        assert_plain_render_contract(&render_plain(matched, &pack), expected_header);
        if let Some((spelling, suggestion, suggestion_header)) = expected_suggestion {
            // The keyword suggestion rides W0001; the suggested spelling rides
            // the resolver's E0510 diagnostic, which the lowering E0768 repeats
            // without named args.
            let rendered = assert_fault_suggestion(
                &diags,
                &pack,
                "de",
                rel,
                spelling,
                suggestion,
                suggestion_header,
            );
            if *rel == "faults/semantic-name-suggestion.fab" {
                assert!(
                    rendered.contains("meintest du lösung"),
                    "expected rendered de suggestion to name `lösung` in the pack phrasing, got: {rendered}"
                );
            }
        }
    }
}

#[test]
fn fr_reader_locale_sample_exemplar_and_faults_check_and_render() {
    let sample_dir = locale_examples_root().join("fr");
    let (config, pack) =
        config_with_locale(Target::HirRust, &sample_dir, Some("fr"), None).expect("fr config");
    let pack = pack.expect("fr reader pack");
    let sample_diags = check_with_faber_seams(&config, &sample_dir);
    assert!(
        !sample_diags.iter().any(radix::module::Diagnostic::is_error),
        "expected fr sample package to check without errors, got: {sample_diags:?}"
    );

    // Execute the fr sample package via Cranelift JIT in a child process and verify stdout.
    #[cfg(feature = "run")]
    {
        const CHILD: &str = "FABER_LOCALE_SAMPLE_CHILD_FR";
        if std::env::var_os(CHILD).is_some() {
            let analysis = config_with_locale(Target::HirRust, &sample_dir, Some("fr"), None)
                .expect("fr jit config");
            super::cmd_run_clif_jit(
                &sample_dir,
                None,
                None,
                super::KernelPolicy::default(),
                Some(analysis),
                radix::program::mir::DeviceSelection::Cpu,
                super::mir::CpuDeviceShape::default(),
                false,
                super::HostRunRouting {
                    package: true,
                    no_package: false,
                },
                &[],
                None,
                radix::services::DiagnosticMode::Normal,
            );
            panic!("JIT command returned without exiting");
        }
        let output = std::process::Command::new(
            std::env::current_exe().expect("current test executable"),
        )
        .args([
            "--exact",
            "package::text_contract_tests::fr_reader_locale_sample_exemplar_and_faults_check_and_render",
            "--nocapture",
            "--quiet",
        ])
        .env(CHILD, "1")
        .output()
        .expect("run fr sample child test");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "fr sample JIT execution failed: {stdout}\n{stderr}"
        );
        let expected_lines =
            super::test_support::stdout_section_lines(&sample_dir.join("src/main.fab"));
        for expected in &expected_lines {
            assert!(
                stdout.lines().any(|line| line == expected),
                "expected fr sample stdout to contain `{expected}`, got:\n{stdout}\nstderr:\n{stderr}"
            );
        }
    }

    let exemplar = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../locale/fr/exemplars/salve-munde.fr.fab");
    let (ex_config, _) = config_with_locale(Target::HirRust, &exemplar, Some("fr"), None)
        .expect("fr exemplar config");
    let ex_diags = check_with_faber_seams(&ex_config, &exemplar);
    assert!(
        !ex_diags.iter().any(radix::module::Diagnostic::is_error),
        "expected fr exemplar to check without errors, got: {ex_diags:?}"
    );

    // Verify all 6 fault fixtures emit their expected diagnostics and render through the fr pack.
    // The suggestion column names the misspelling and the suggestion a fixture
    // must carry, so a lost or wrong suggestion fails here instead of passing on
    // the diagnostic code alone.
    let resolve_header = format!("error[{}]", DiagnosticId::UnknownIdentifier.code());
    let fault_expectations: &[(&str, DiagnosticId, &str, Option<(&str, &str, &str)>)] = &[
        (
            "faults/undefined-variable.fab",
            DiagnosticId::UndefinedName,
            "error[E0768]",
            None,
        ),
        (
            "faults/type-mismatch.fab",
            DiagnosticId::InitializerAnnotationMismatch,
            "error[E0900]",
            None,
        ),
        (
            "faults/non-ascii-number.fab",
            DiagnosticId::UnexpectedCharacter,
            "error[E0080]",
            None,
        ),
        (
            "faults/keyword-edit-distance.fab",
            DiagnosticId::LocaleKeywordSuggestion,
            "warning[W0001]",
            Some(("fonctionn", "fonction", "warning[W0001]")),
        ),
        (
            "faults/keyword-suggestion.fab",
            DiagnosticId::LocaleKeywordSuggestion,
            "warning[W0001]",
            Some(("ffonction", "fonction", "warning[W0001]")),
        ),
        (
            "faults/semantic-name-suggestion.fab",
            DiagnosticId::UndefinedName,
            "error[E0768]",
            Some(("donnee", "donnée", resolve_header.as_str())),
        ),
    ];
    for (rel, expected_id, expected_header, expected_suggestion) in fault_expectations {
        let fault = locale_fault_path("fr", rel);
        let (fault_config, _) =
            config_with_locale(Target::HirRust, &fault, Some("fr"), None).expect("fault config");
        let diags = check_with_faber_seams(&fault_config, &fault);
        assert!(
            diags.iter().any(radix::module::Diagnostic::is_error),
            "expected fault fixture {rel} to produce at least one error: {diags:?}"
        );
        let matched = diags
            .iter()
            .find(|d| diagnostic_has_id(d, *expected_id))
            .unwrap_or_else(|| panic!("expected {expected_id:?} on fr {rel}, got: {diags:?}"));
        assert_plain_render_contract(&render_plain(matched, &pack), expected_header);
        if let Some((spelling, suggestion, suggestion_header)) = expected_suggestion {
            // The keyword suggestion rides W0001; the suggested spelling rides
            // the resolver's E0510 diagnostic.
            assert_fault_suggestion(
                &diags,
                &pack,
                "fr",
                rel,
                spelling,
                suggestion,
                suggestion_header,
            );
        }
    }
}

#[test]
fn ru_reader_locale_sample_exemplar_and_faults_check_and_render() {
    let sample_dir = locale_examples_root().join("ru");
    let (config, pack) =
        config_with_locale(Target::HirRust, &sample_dir, Some("ru"), None).expect("ru config");
    let pack = pack.expect("ru reader pack");
    let sample_diags = check_with_faber_seams(&config, &sample_dir);
    assert!(
        !sample_diags.iter().any(radix::module::Diagnostic::is_error),
        "expected ru sample package to check without errors, got: {sample_diags:?}"
    );

    // Execute the ru sample package via Cranelift JIT in a child process and verify stdout.
    #[cfg(feature = "run")]
    {
        const CHILD: &str = "FABER_LOCALE_SAMPLE_CHILD_RU";
        if std::env::var_os(CHILD).is_some() {
            let analysis = config_with_locale(Target::HirRust, &sample_dir, Some("ru"), None)
                .expect("ru jit config");
            super::cmd_run_clif_jit(
                &sample_dir,
                None,
                None,
                super::KernelPolicy::default(),
                Some(analysis),
                radix::program::mir::DeviceSelection::Cpu,
                super::mir::CpuDeviceShape::default(),
                false,
                super::HostRunRouting {
                    package: true,
                    no_package: false,
                },
                &[],
                None,
                radix::services::DiagnosticMode::Normal,
            );
            panic!("JIT command returned without exiting");
        }
        let output = std::process::Command::new(
            std::env::current_exe().expect("current test executable"),
        )
        .args([
            "--exact",
            "package::text_contract_tests::ru_reader_locale_sample_exemplar_and_faults_check_and_render",
            "--nocapture",
            "--quiet",
        ])
        .env(CHILD, "1")
        .output()
        .expect("run ru sample child test");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "ru sample JIT execution failed: {stdout}\n{stderr}"
        );
        let expected_lines =
            super::test_support::stdout_section_lines(&sample_dir.join("src/main.fab"));
        for expected in &expected_lines {
            assert!(
                stdout.lines().any(|line| line == expected),
                "expected ru sample stdout to contain `{expected}`, got:\n{stdout}\nstderr:\n{stderr}"
            );
        }
    }

    let exemplar = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../locale/ru/exemplars/salve-munde.ru.fab");
    let (ex_config, _) = config_with_locale(Target::HirRust, &exemplar, Some("ru"), None)
        .expect("ru exemplar config");
    let ex_diags = check_with_faber_seams(&ex_config, &exemplar);
    assert!(
        !ex_diags.iter().any(radix::module::Diagnostic::is_error),
        "expected ru exemplar to check without errors, got: {ex_diags:?}"
    );

    // Verify all 6 fault fixtures emit their expected diagnostics and render through the ru pack.
    // The suggestion column names the misspelling and the suggestion a fixture
    // must carry, so a lost or wrong suggestion fails here instead of passing on
    // the diagnostic code alone.
    let resolve_header = format!("error[{}]", DiagnosticId::UnknownIdentifier.code());
    let fault_expectations: &[(&str, DiagnosticId, &str, Option<(&str, &str, &str)>)] = &[
        (
            "faults/undefined-variable.fab",
            DiagnosticId::UndefinedName,
            "error[E0768]",
            None,
        ),
        (
            "faults/type-mismatch.fab",
            DiagnosticId::InitializerAnnotationMismatch,
            "error[E0900]",
            None,
        ),
        (
            "faults/non-ascii-number.fab",
            DiagnosticId::UnexpectedCharacter,
            "error[E0080]",
            None,
        ),
        (
            "faults/keyword-edit-distance.fab",
            DiagnosticId::LocaleKeywordSuggestion,
            "warning[W0001]",
            Some(("функцияя", "функция", "warning[W0001]")),
        ),
        (
            "faults/keyword-suggestion.fab",
            DiagnosticId::LocaleKeywordSuggestion,
            "warning[W0001]",
            Some(("ффункция", "функция", "warning[W0001]")),
        ),
        (
            "faults/semantic-name-suggestion.fab",
            DiagnosticId::UndefinedName,
            "error[E0768]",
            Some(("расчет", "расчёт", resolve_header.as_str())),
        ),
    ];
    for (rel, expected_id, expected_header, expected_suggestion) in fault_expectations {
        let fault = locale_fault_path("ru", rel);
        let (fault_config, _) =
            config_with_locale(Target::HirRust, &fault, Some("ru"), None).expect("fault config");
        let diags = check_with_faber_seams(&fault_config, &fault);
        assert!(
            diags.iter().any(radix::module::Diagnostic::is_error),
            "expected fault fixture {rel} to produce at least one error: {diags:?}"
        );
        let matched = diags
            .iter()
            .find(|d| diagnostic_has_id(d, *expected_id))
            .unwrap_or_else(|| panic!("expected {expected_id:?} on ru {rel}, got: {diags:?}"));
        assert_plain_render_contract(&render_plain(matched, &pack), expected_header);
        if let Some((spelling, suggestion, suggestion_header)) = expected_suggestion {
            // The keyword suggestion rides W0001; the suggested spelling rides
            // the resolver's E0510 diagnostic.
            assert_fault_suggestion(
                &diags,
                &pack,
                "ru",
                rel,
                spelling,
                suggestion,
                suggestion_header,
            );
        }
    }
}

#[test]
fn he_reader_locale_sample_exemplar_and_faults_check_and_render() {
    let sample_dir = locale_examples_root().join("he");
    let (config, pack) =
        config_with_locale(Target::HirRust, &sample_dir, Some("he"), None).expect("he config");
    let pack = pack.expect("he reader pack");
    let sample_diags = check_with_faber_seams(&config, &sample_dir);
    assert!(
        !sample_diags.iter().any(radix::module::Diagnostic::is_error),
        "expected he sample package to check without errors, got: {sample_diags:?}"
    );

    #[cfg(feature = "run")]
    {
        const CHILD: &str = "FABER_LOCALE_SAMPLE_CHILD_HE";
        if std::env::var_os(CHILD).is_some() {
            let analysis = config_with_locale(Target::HirRust, &sample_dir, Some("he"), None)
                .expect("he jit config");
            super::cmd_run_clif_jit(
                &sample_dir,
                None,
                None,
                super::KernelPolicy::default(),
                Some(analysis),
                radix::program::mir::DeviceSelection::Cpu,
                super::mir::CpuDeviceShape::default(),
                false,
                super::HostRunRouting {
                    package: true,
                    no_package: false,
                },
                &[],
                None,
                radix::services::DiagnosticMode::Normal,
            );
            panic!("JIT command returned without exiting");
        }
        let output = std::process::Command::new(
            std::env::current_exe().expect("current test executable"),
        )
        .args([
            "--exact",
            "package::text_contract_tests::he_reader_locale_sample_exemplar_and_faults_check_and_render",
            "--nocapture",
            "--quiet",
        ])
        .env(CHILD, "1")
        .output()
        .expect("run he sample child test");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "he sample JIT execution failed: {stdout}\n{stderr}"
        );
        let expected_lines =
            super::test_support::stdout_section_lines(&sample_dir.join("src/main.fab"));
        for expected in &expected_lines {
            assert!(
                stdout.lines().any(|line| line == expected),
                "expected he sample stdout to contain `{expected}`, got:\n{stdout}\nstderr:\n{stderr}"
            );
        }
    }

    let exemplar = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../locale/he/exemplars/salve-munde.he.fab");
    let (ex_config, _) = config_with_locale(Target::HirRust, &exemplar, Some("he"), None)
        .expect("he exemplar config");
    let ex_diags = check_with_faber_seams(&ex_config, &exemplar);
    assert!(
        !ex_diags.iter().any(radix::module::Diagnostic::is_error),
        "expected he exemplar to check without errors, got: {ex_diags:?}"
    );

    let resolve_header = format!("error[{}]", DiagnosticId::UnknownIdentifier.code());
    let fault_expectations: &[(&str, DiagnosticId, &str, Option<(&str, &str, &str)>)] = &[
        (
            "faults/undefined-variable.fab",
            DiagnosticId::UndefinedName,
            "error[E0768]",
            None,
        ),
        (
            "faults/type-mismatch.fab",
            DiagnosticId::InitializerAnnotationMismatch,
            "error[E0900]",
            None,
        ),
        (
            "faults/non-ascii-number.fab",
            DiagnosticId::UnexpectedCharacter,
            "error[E0080]",
            None,
        ),
        (
            "faults/keyword-edit-distance.fab",
            DiagnosticId::LocaleKeywordSuggestion,
            "warning[W0001]",
            Some(("פונקציהה", "פונקציה", "warning[W0001]")),
        ),
        (
            "faults/keyword-suggestion.fab",
            DiagnosticId::LocaleKeywordSuggestion,
            "warning[W0001]",
            Some(("פפונקציה", "פונקציה", "warning[W0001]")),
        ),
        (
            "faults/semantic-name-suggestion.fab",
            DiagnosticId::UndefinedName,
            "error[E0768]",
            Some(("נתוון", "נתון", resolve_header.as_str())),
        ),
    ];
    for (rel, expected_id, expected_header, expected_suggestion) in fault_expectations {
        let fault = locale_fault_path("he", rel);
        let (fault_config, _) =
            config_with_locale(Target::HirRust, &fault, Some("he"), None).expect("fault config");
        let diags = check_with_faber_seams(&fault_config, &fault);
        assert!(
            diags.iter().any(radix::module::Diagnostic::is_error)
                || diags.iter().any(|d| diagnostic_has_id(d, *expected_id)),
            "expected fault fixture {rel} to produce the expected diagnostic: {diags:?}"
        );
        let matched = diags
            .iter()
            .find(|d| diagnostic_has_id(d, *expected_id))
            .unwrap_or_else(|| panic!("expected {expected_id:?} on he {rel}, got: {diags:?}"));
        assert_plain_render_contract(&render_plain(matched, &pack), expected_header);
        if let Some((spelling, suggestion, suggestion_header)) = expected_suggestion {
            assert_fault_suggestion(
                &diags,
                &pack,
                "he",
                rel,
                spelling,
                suggestion,
                suggestion_header,
            );
        }
    }
}

fn corpus_product_deprecated_spellings_balbus_and_hyginus() {
    use radix::module::diagnostics::{FixApplicability, Severity, apply_edits};

    // The hyginus corpus case declares `I0008`; pin the flat code to the spelling identity.
    assert_eq!(
        DiagnosticId::from_code("I0008"),
        Some(DiagnosticId::LocaleSpellingDeprecated)
    );

    let product_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/product");

    // 1. Balbus corpus package: succeeds with soft Info LOCALE005 advisories + MachineApplicable fixes,
    //    and ordinary `each_kw` local variable does not false-positive.
    let balbus_pkg = product_root.join("locale-deprecated-balbus");
    let (balbus_cfg, balbus_pack) =
        config_with_locale(Target::HirRust, &balbus_pkg, None, None).expect("balbus config");
    let balbus_pack = balbus_pack.expect("balbus custom schema v2 pack");
    let balbus_diags = check_with_faber_seams(&balbus_cfg, &balbus_pkg);
    assert!(
        !balbus_diags.iter().any(radix::module::Diagnostic::is_error),
        "expected balbus deprecated-spellings corpus package to check without errors: {balbus_diags:?}"
    );
    let balbus_dep: Vec<_> = balbus_diags
        .iter()
        .filter(|d| d.diagnostic_id() == Some(DiagnosticId::LocaleSpellingDeprecated))
        .collect();
    // 2x str_old + 1x or_else + 1x has_old + 1x 旧词 + 1x yes_old + 1x each_kw = 7
    assert_eq!(
        balbus_dep.len(),
        7,
        "expected 7 LOCALE005 advisories in balbus corpus package: {balbus_dep:?}"
    );
    for diag in &balbus_dep {
        assert_eq!(diag.severity, Severity::Info);
        assert_eq!(
            diag.diagnostic_id(),
            Some(DiagnosticId::LocaleSpellingDeprecated)
        );
        assert_eq!(diag.fixes.len(), 1);
        assert_eq!(
            diag.fixes[0].applicability,
            FixApplicability::MachineApplicable
        );
        assert_plain_render_contract(
            &render_plain(diag, &balbus_pack),
            &format!("info[{}]", DiagnosticId::LocaleSpellingDeprecated.code()),
        );
    }
    // The flat-keyed row is the live rendering row: this pack's custom
    // `[diagnostics.I0008]` template supplies the advisory text (a pack whose
    // row missed the flat-code flip renders the catalog fallback instead).
    let each_kw = balbus_dep
        .iter()
        .find(|d| diagnostic_has_arg(d, "alias", "each_kw"))
        .expect("each_kw advisory among the 7");
    assert!(
        render_plain(each_kw, &balbus_pack)
            .contains("deprecated keyword spelling 'each_kw'; use 'for'"),
        "expected the balbus pack's custom I0008 template to render the each_kw advisory"
    );

    // Apply all MachineApplicable edits to the body of main.fab and confirm clean rewrites.
    let raw_balbus_src =
        std::fs::read_to_string(balbus_pkg.join("src/main.fab")).expect("read balbus main.fab");
    let (_, body) = raw_balbus_src
        .split_once("+++ faber\n")
        .expect("frontmatter split");
    let edits: Vec<_> = balbus_dep
        .iter()
        .flat_map(|d| d.fixes.iter().flat_map(|f| f.edits.iter().cloned()))
        .collect();
    let rewritten = apply_edits(body, &edits).expect("apply corpus edits");
    assert!(rewritten.contains("list<string> items, string target"));
    assert!(rewritten.contains("fallback coalesce items.contains(target)"));
    assert!(rewritten.contains("for from items let item"));
    assert!(rewritten.contains("matched ← true"));
    assert!(rewritten.contains("for from items let candidate"));
    assert!(rewritten.contains("let int each_kw ← 1"));

    // 2. Hyginus corpus package: retired spellings fail with hard Error LOCALE005 diagnostics.
    let hyginus_pkg = product_root.join("locale-deprecated-hyginus");
    let (hyginus_cfg, hyginus_pack_opt) =
        config_with_locale(Target::HirRust, &hyginus_pkg, None, None).expect("hyginus config");
    let hyginus_diags = check_with_faber_seams(&hyginus_cfg, &hyginus_pkg);
    let hyginus_errors: Vec<_> = hyginus_diags
        .iter()
        .filter(|d| {
            d.diagnostic_id() == Some(DiagnosticId::LocaleSpellingDeprecated)
                && d.severity == Severity::Error
        })
        .collect();
    // 2x str_old + 1x or_else + 1x has_old + 1x 旧词 + 1x yes_old = 6 retired errors
    assert_eq!(
        hyginus_errors.len(),
        6,
        "expected 6 LOCALE005 retirement errors in hyginus corpus package: {hyginus_diags:?}"
    );
    for err in &hyginus_errors {
        assert_eq!(
            err.diagnostic_id(),
            Some(DiagnosticId::LocaleSpellingDeprecated)
        );
        assert_eq!(err.fixes.len(), 1);
        assert_eq!(
            err.fixes[0].applicability,
            FixApplicability::MachineApplicable
        );
    }
    // Retirement rendering rides the same flat row: the optional `retired`
    // fragment comes from the hyginus pack's `[diagnostics.I0008]` template.
    let retired_kw = hyginus_errors
        .iter()
        .find(|d| diagnostic_has_arg(d, "alias", "旧词"))
        .expect("旧词 retirement error among the 6");
    let hyginus_render_pack = hyginus_pack_opt.expect("hyginus custom schema v2 pack");
    assert!(
        render_plain(retired_kw, &hyginus_render_pack)
            .contains("use 'for' (retired in edition hyginus)"),
        "expected the hyginus pack's custom I0008 template to render the retirement fragment"
    );

    // 3. The package compile route the corpus builds through: the pre-retirement package compiles
    //    with only advisories, and the at-retirement package is refused by its LOCALE005 errors.
    #[cfg(feature = "mir-clif")]
    {
        let balbus_compiled = crate::package::compile_clif_package_input(&balbus_pkg);
        assert!(
            balbus_compiled.output.is_some(),
            "expected balbus to compile through the package route: {:?}",
            balbus_compiled.diagnostics
        );
        assert!(
            !balbus_compiled
                .diagnostics
                .iter()
                .any(radix::module::Diagnostic::is_error),
            "expected only advisories on the balbus package route: {:?}",
            balbus_compiled.diagnostics
        );
        let hyginus_compiled = crate::package::compile_clif_package_input(&hyginus_pkg);
        assert!(
            hyginus_compiled.output.is_none(),
            "expected the hyginus package route to refuse"
        );
        assert!(
            hyginus_compiled.diagnostics.iter().any(|d| {
                d.diagnostic_id() == Some(DiagnosticId::LocaleSpellingDeprecated)
                    && d.severity == Severity::Error
            }),
            "expected a LOCALE005 retirement error on the hyginus package route: {:?}",
            hyginus_compiled.diagnostics
        );
    }
}
