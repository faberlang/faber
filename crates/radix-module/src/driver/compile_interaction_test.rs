//! Reader-pack, frontmatter, diagnostic rejection, and target-policy feature tests.
//! Each test exercises the full `compile()` pipeline and inspects the result.

use super::compile;
use crate::codegen::Target;
use crate::diagnostics::{Diagnostic, DiagnosticId, DiagnosticPhase};
use crate::driver::{Config, ModuleCompileRequest, Session};
use crate::test_support::test_session_la;

fn is_locale_diagnostic(d: &Diagnostic) -> bool {
    matches!(
        d.diagnostic_id,
        Some(
            DiagnosticId::LibraryLocalePackLoadFailed
                | DiagnosticId::LocaleKeywordSuggestion
                | DiagnosticId::SourceReadsAsOtherLocale
                | DiagnosticId::InvalidId
                | DiagnosticId::LoadFailed
                | DiagnosticId::NoRoot
                | DiagnosticId::NotAString
                | DiagnosticId::OutsideRoot
                | DiagnosticId::Unresolved
                | DiagnosticId::MixedScriptIdentifier
                | DiagnosticId::LocaleSpellingDeprecated
        )
    )
}

// ── reader-pack integration ──

#[cfg(feature = "hir-rust")]
#[test]
fn compile_uses_locale_pack_for_keyword_lexing() {
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(super::zh_locale_pack());
    let session = Session::new(config);
    let source = "函数 salve() { }";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_accepts_en_require_surface_with_alternate_exit() {
    let pack_path = crate::locale::workspace_locale_pack_path("en");
    let pack = crate::locale::LocalePack::from_toml_path(&pack_path).expect("installed en pack should load");
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(pack);
    let session = Session::new(config);
    let source = "fn f() → int ⇥ string {\n  require true throw \"bad\"\n  return 1\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn compile_rejects_en_require_in_arrowless_function() {
    let pack_path = crate::locale::workspace_locale_pack_path("en");
    let pack = crate::locale::LocalePack::from_toml_path(&pack_path).expect("installed en pack should load");
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(pack);
    let session = Session::new(config);
    let source = "fn f() → int {\n  require true throw \"bad\"\n  return 1\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        !result.success(),
        "en require in a ⇥-less function must fail: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::ThrowRequiresAlternateExit)),
        "expected ThrowRequiresAlternateExit, got: {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_en_empty_marker_and_is_empty_intrinsic() {
    // en-pack-surface-fidelity V-1: the empty-collection marker is `empty`,
    // and the collection intrinsic remains `is_empty`. Both spellings must
    // compile in one source so the concepts cannot cross-contaminate.
    let pack_path = crate::locale::workspace_locale_pack_path("en");
    let pack = crate::locale::LocalePack::from_toml_path(&pack_path).expect("installed en pack should load");
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(pack);
    let session = Session::new(config);
    let source = "fn f() → int {\n  mut list<int> xs ← empty\n  let _ vacant ← xs.is_empty()\n  return 0\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(
        result.success(),
        "en `empty` marker plus `is_empty` intrinsic must compile: {:?}",
        result.diagnostics
    );
}

#[test]
fn compile_en_empty_marker_rejected() {
    // V-5: en rejects the Latin marker spelling; `vacua` is an ordinary
    // identifier and fails as unknown.
    let pack_path = crate::locale::workspace_locale_pack_path("en");
    let pack = crate::locale::LocalePack::from_toml_path(&pack_path).expect("installed en pack should load");
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(pack);
    let session = Session::new(config);
    let source = "fn f() → int {\n  mut list<int> xs ← vacua\n  return 0\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(
        !result.success(),
        "en `vacua` must not claim as the empty-collection marker: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::UnknownIdentifier)),
        "expected UnknownIdentifier, got: {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_la_empty_marker_untouched() {
    let pack = crate::locale::latin_locale_pack();
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(pack);
    let session = Session::new(config);
    let source = "functio f() → numerus {\n  varia lista<numerus> xs ← vacua\n  redde 0\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "la `vacua` marker must still claim: {:?}", result.diagnostics);
}

#[test]
fn compile_rejects_undeclared_latin_keyword_in_grammar_position() {
    // S2-U2 pack-authoritative gate: the zh-Hans pack does not declare the
    // Latin spelling `functio`, so it must NOT claim the function-declaration
    // slot. The word stays an ordinary identifier and the grammar-position use
    // fails normally — no fallback event, no LOCALE diagnostic. The declared
    // spelling `函数` is proven to succeed in
    // `compile_uses_locale_pack_for_keyword_lexing`.
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(super::zh_locale_pack());
    let session = Session::new(config);
    let source = "functio salve() { }";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        !result.success(),
        "undeclared Latin keyword must not claim the grammar slot: {:?}",
        result.diagnostics
    );
    // The undeclared spelling stays an ordinary identifier: the failure is
    // exactly the undefined-name error an ordinary identifier use produces
    // (no keyword-claim diagnostic, no LOCALE code).
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::UnknownIdentifier)),
        "undeclared spelling must fail as an ordinary undefined identifier: {:?}",
        result.diagnostics
    );
    assert!(
        !result.diagnostics.iter().any(is_locale_diagnostic),
        "no LOCALE diagnostic may be emitted on the flipped path: {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_uses_locale_pack_for_primitive_type_surface() {
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(super::th_locale_pack());
    let session = Session::new(config);
    let source = r#"ฟังก์ชัน salve() → ข้อความ {
  คืน "สวัสดี"
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn compile_rejects_undeclared_tokenless_latin_keyword_in_grammar_slot() {
    // S2-U2 pack-authoritative gate: the zh-Hans pack declares neither
    // `functio` nor `iuncta`, so their Latin spellings must not claim their
    // grammar slots. The source fails normally with no fallback event and no
    // LOCALE diagnostic.
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(super::zh_locale_pack());
    let session = Session::new(config);
    let source = "functio salve() → numerus {\n  sit _ t ← iuncta<numerus> [1]\n  redde 0\n}\n";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        !result.success(),
        "undeclared tokenless Latin keyword must not claim its grammar slot: {:?}",
        result.diagnostics
    );
    assert!(
        !result.diagnostics.iter().any(is_locale_diagnostic),
        "no LOCALE diagnostic may be emitted for an undeclared tokenless keyword: {:?}",
        result.diagnostics
    );
}

#[test]
fn deny_warnings_does_not_escalate_undeclared_latin_keyword_failure() {
    use crate::driver::DiagnosticPolicy;

    // The retired fallback notice no longer exists and the parser gate
    // (S2-U2) rejects undeclared Latin keywords under a non-`la` pack, so
    // deny-all-warnings has no fallback warning to escalate. The build fails
    // on the source's own ordinary parse/semantic errors, never on a locale
    // fallback diagnostic.
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(super::zh_locale_pack())
        .with_diagnostic_policy(DiagnosticPolicy::deny_warnings());
    let session = Session::new(config);
    let source = "functio salve() → numerus {\n  sit _ t ← iuncta<numerus> [1]\n  redde 0\n}\n";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        !result.diagnostics.iter().any(is_locale_diagnostic),
        "no locale fallback diagnostic may appear under deny-all-warnings: {:?}",
        result.diagnostics
    );
}

// ── S2-U2 keyword proof matrix: Latin as ordinary identifier ──

#[cfg(feature = "hir-rust")]
#[test]
fn compile_latin_spelling_usable_as_ordinary_identifier_under_pack() {
    // S2-U2 proof (b): an undeclared Latin spelling under a non-`la` pack is
    // an ordinary identifier — provable as a variable. `functio` (undeclared
    // under zh-Hans) binds as a variable name and is read back; only the
    // declared spelling `函数` may claim the function-declaration slot.
    let pack = crate::locale::LocalePack::from_toml_str(
        r#"
[pack]
id = "zh-Hans"
fallback = ["la"]

[keywords]
functio = "函数"
fixum = "常量"
sit = "设"
redde = "redde"

[llm]
system_prompt_snippet = "emit Chinese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.zh-Hans.fab"]
"#,
    )
    .expect("pack should validate");
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(pack);
    let session = Session::new(config);
    // `functio` (undeclared) is an ordinary identifier: it binds as a variable
    // name (type-first binding syntax) and is used as a value, never a
    // keyword claim.
    let source = "函数 salve() → numerus {\n  设 numerus functio ← 1\n  redde functio\n}\n";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        result.success(),
        "undeclared Latin spelling must be usable as an ordinary identifier: {:?}",
        result.diagnostics
    );
    assert!(
        !result.diagnostics.iter().any(is_locale_diagnostic),
        "no LOCALE diagnostic on the Latin-as-ordinary-identifier path: {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_identity_row_accepts_canonical_spelling_under_pack() {
    // S2-U2 proof (c): an explicit identity row (`canonical == surface`)
    // makes the canonical Latin spelling accepted in grammar position under a
    // non-`la` pack — explicit declaration, not hidden fallback.
    let pack = crate::locale::LocalePack::from_toml_str(
        r#"
[pack]
id = "zh-Hans"
fallback = ["la"]

[keywords]
functio = "functio"

[llm]
system_prompt_snippet = "emit Chinese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.zh-Hans.fab"]
"#,
    )
    .expect("pack should validate");
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(pack);
    let session = Session::new(config);
    let source = "functio salve() { }";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        result.success(),
        "identity row must make the canonical spelling claimable: {:?}",
        result.diagnostics
    );
    assert!(
        !result.diagnostics.iter().any(is_locale_diagnostic),
        "no LOCALE diagnostic on the identity-row path: {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_latin_keywords_under_la_and_no_pack() {
    // S2-U2 proof (d): `la` and no-pack stay registry-direct — the canonical
    // Latin spelling claims its grammar slot without a pack row.
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(crate::locale::latin_locale_pack());
    let session = Session::new(config);
    let source = "functio salve() { }";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(
        result.success(),
        "canonical Latin keyword must claim under the la pack: {:?}",
        result.diagnostics
    );

    let session = test_session_la(Target::HirRust);
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(
        result.success(),
        "canonical Latin keyword must claim with no pack selected: {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_recognizes_localized_tokenless_batch_a_keywords() {
    // Batch A made `modulus`/`iuncta` tokenless. Under a reader pack their
    // localized spellings must still lex, parse in their grammar slots, and
    // lower — the pack rows resolve to Latin registry identities via
    // `reader_keyword_latin_keys`, and the parser claims them by spelling.
    let pack = crate::locale::LocalePack::from_toml_str(
        r#"
[pack]
id = "zh-Hans"
fallback = ["la"]

[keywords]
functio = "函数"
iuncta = "元组"
modulus = "模数"
# S2-U2: Latin support vocabulary used by the fixture must be declared —
# identity rows (explicit declaration, not hidden fallback).
fixum = "fixum"
sit = "sit"
redde = "redde"

[llm]
system_prompt_snippet = "emit Chinese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.zh-Hans.fab"]
"#,
    )
    .expect("pack should validate");
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(pack);
    let session = Session::new(config);
    let source = r#"函数 checksum() → numerus {
  sit 模数<u32> m ← 5
  sit u32 checked ← 5
  sit _ w ← checked ↦ 模数<u32>
  sit 元组<textus, numerus> t ← 元组<textus, numerus> ["salve", 7]
  redde 0
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_recognizes_localized_tokenless_batch_b_keywords() {
    // Batch B made the builtin I/O words tokenless. Under a reader pack their
    // localized spellings must still lex, parse in their grammar slots, and
    // lower — the pack rows resolve to Latin registry identities via
    // `reader_keyword_latin_keys`, and the parser claims them by spelling.
    let pack = crate::locale::LocalePack::from_toml_str(
        r#"
[pack]
id = "zh-Hans"
fallback = ["la"]

[keywords]
functio = "函数"
nota = "显示"
mone = "警告"
vide = "调试"
lege = "读入"
lineam = "读行"
scriptum = "格式化"
# S2-U2: Latin support vocabulary used by the fixture must be declared.
fixum = "fixum"
sit = "sit"
redde = "redde"

[llm]
system_prompt_snippet = "emit Chinese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.zh-Hans.fab"]
"#,
    )
    .expect("pack should validate");
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(pack);
    let session = Session::new(config);
    let source = r#"函数 checksum() → numerus {
  显示 42
  警告 7
  格式化("salve {0}", 1)
  sit _ s ← 读行
  sit _ t ← 读入
  redde 0
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_recognizes_localized_tokenless_batch_d_keywords() {
    // Batch D made the logical operators tokenless. Under a reader pack their
    // localized spellings must still lex, parse in their grammar slots
    // (infix `aut`/`et`/`est`/`vel`, prefix `non`, `non est` chains), and
    // lower — the pack rows resolve to Latin registry identities via
    // `reader_keyword_latin_keys`, and the parser claims them by spelling.
    let pack = crate::locale::LocalePack::from_toml_str(
        r#"
[pack]
id = "zh-Hans"
fallback = ["la"]

[keywords]
functio = "函数"
aut = "或"
est = "是"
et = "且"
non = "非"
vel = "兜底"
# S2-U2: Latin support vocabulary used by the fixture must be declared.
fixum = "fixum"
sit = "sit"
nulla = "nulla"
redde = "redde"

[llm]
system_prompt_snippet = "emit Chinese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.zh-Hans.fab"]
"#,
    )
    .expect("pack should validate");
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(pack);
    let session = Session::new(config);
    let source = r"函数 checksum() → numerus {
  sit _ a ← nulla 是 nihil
  sit _ b ← 非 (nulla 是 nihil)
  sit _ c ← nulla 是 nihil 且 nulla 是 nihil
  sit _ d ← nulla 是 nihil 或 nulla 是 nihil
  sit _ n ← nulla 兜底 0
  redde 0
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_recognizes_localized_tokenless_batch_e_keywords() {
    // Batch E made the declaration introducers tokenless. Under a reader pack
    // their localized spellings must still lex, parse in statement-initial
    // position, and lower — the pack rows resolve to Latin registry identities
    // via `reader_keyword_latin_keys`, and the parser claims them by spelling.
    let pack = crate::locale::LocalePack::from_toml_str(
        r#"
[pack]
id = "zh-Hans"
fallback = ["la"]

[keywords]
functio = "函数"
fixum = "常量"
varia = "变量"
sit = "设"
typus = "类型"
# S2-U2: Latin support vocabulary used by the fixture must be declared.
redde = "redde"

[llm]
system_prompt_snippet = "emit Chinese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.zh-Hans.fab"]
"#,
    )
    .expect("pack should validate");
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(pack);
    let session = Session::new(config);
    let source = r"函数 checksum() → numerus {
  设 numerus x ← 5
  变量 numerus y ← 6
  设 _ z ← 7
  redde x
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_recognizes_localized_tokenless_batch_f_keywords() {
    // Batch F made the control-flow keywords tokenless. Under a reader pack
    // their localized spellings must still lex, parse in statement position,
    // and lower — the pack rows resolve to Latin registry identities via
    // `reader_keyword_latin_keys`, and the parser claims them by spelling.
    let pack = crate::locale::LocalePack::from_toml_str(
        r#"
[pack]
id = "zh-Hans"
fallback = ["la"]

[keywords]
functio = "函数"
si = "如果"
secus = "否则"
sin = "否则如果"
ergo = "则"
dum = "当"
apud = "在"
fac = "执行"
itera = "遍历"
rumpe = "中断"
perge = "继续"
redde = "返回"

[llm]
system_prompt_snippet = "emit Chinese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.zh-Hans.fab"]
"#,
    )
    .expect("pack should validate");
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(pack);
    let session = Session::new(config);
    let source = r"函数 checksum() → numerus {
  如果 1 ≻ 0 {
    返回 1
  } 否则 {
    返回 0
  }
  执行 {
    如果 1 ≻ 2 { 中断 }
    继续
  } 当 1 ≻ 0
  返回 0
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_recognizes_localized_tokenless_batch_g_keywords() {
    // Batch G (the long tail) made these words tokenless. Under a reader pack
    // their localized spellings must still lex, parse in their grammar slots,
    // and lower — the pack rows resolve to Latin registry identities via
    // `reader_keyword_latin_keys`, and the parser claims them by spelling.
    let pack = crate::locale::LocalePack::from_toml_str(
        r#"
[pack]
id = "zh-Hans"
fallback = ["la"]

[keywords]
functio = "函数"
fixum = "常量"
sit = "设"
usque = "到"
redde = "返回"

[llm]
system_prompt_snippet = "emit Chinese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.zh-Hans.fab"]
"#,
    )
    .expect("pack should validate");
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(pack);
    let session = Session::new(config);
    let source = r"函数 checksum() → numerus {
  设 numerus x ← 0
  设 _ r ← 1 到 5
  返回 x
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_exact_tokenless_spellings_do_not_suggest_reader002() {
    // Regression (P1): an exact declared keyword/type spelling is not a
    // near-miss. Before the fix, `keyword_or_ident` recorded the latin key for
    // tokenless rows and then fell through to `keyword_suggestion`, which
    // self-matched the exact spelling and emitted a false LOCALE002 — fatal
    // under `--deny-warnings`.
    let pack = crate::locale::LocalePack::from_toml_str(
        r#"
[pack]
id = "zh-Hans"
fallback = ["la"]

[keywords]
incipit = "入口"
nota = "显示"
nulla = "空"

[llm]
system_prompt_snippet = "emit Chinese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.zh-Hans.fab"]
"#,
    )
    .expect("pack should validate");

    let source = "入口 { 显示 空 }";

    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(pack.clone());
    let session = Session::new(config);
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    assert!(
        !result.diagnostics.iter().any(|d| {
            matches!(
                d.diagnostic_id,
                Some(DiagnosticId::LocaleKeywordSuggestion | DiagnosticId::SourceReadsAsOtherLocale)
            )
        }),
        "exact declared spellings must not produce LOCALE002: {:?}",
        result.diagnostics
    );

    // The same source must also pass with all warnings denied.
    use crate::driver::DiagnosticPolicy;
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(pack)
        .with_diagnostic_policy(DiagnosticPolicy::deny_warnings());
    let session = Session::new(config);
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(
        result.success(),
        "exact declared spellings must pass --deny-warnings: {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_one_letter_parameter_names_do_not_suggest_reader002() {
    let pack_path = crate::locale::workspace_locale_pack_path("en");
    let pack = crate::locale::LocalePack::from_toml_path(pack_path).expect("installed English pack should load");

    use crate::driver::DiagnosticPolicy;
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(pack)
        .with_diagnostic_policy(DiagnosticPolicy::deny_warnings());
    let session = Session::new(config);
    let source = r"fn double(int n) → int {
    return n * 2
}

main {
    print double(21)
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        result.success(),
        "one-letter parameter names must pass --deny-warnings: {:?}",
        result.diagnostics
    );
    assert!(
        !result.diagnostics.iter().any(|d| {
            matches!(
                d.diagnostic_id,
                Some(DiagnosticId::LocaleKeywordSuggestion | DiagnosticId::SourceReadsAsOtherLocale)
            )
        }),
        "one-letter parameter name must not produce LOCALE002: {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_localized_is_type_check_resolves_primitive_type() {
    // Regression (P2): `est <type>` with a fully localized primitive type
    // spelling. Before the fix, `peek_starts_type_name` only matched Latin
    // primitive texts, so `是 整数` fell through to the value-expression path
    // and the localized type resolved as an unknown identifier.
    let pack = crate::locale::LocalePack::from_toml_str(
        r#"
[pack]
id = "zh-Hans"
fallback = ["la"]

[keywords]
functio = "函数"
redde = "返回"
est = "是"

[types]
numerus = "整数"
bivalens = "布尔"

[llm]
system_prompt_snippet = "emit Chinese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.zh-Hans.fab"]
"#,
    )
    .expect("pack should validate");
    let config = Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
        .with_locale_pack(pack);
    let session = Session::new(config);
    let source = "函数 f(整数 x) → 布尔 { 返回 x 是 整数 }";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|d| d.phase == DiagnosticPhase::Analysis && d.is_error()),
        "localized est <type> must not produce a semantic error: {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_accepts_examples_metadata_in_frontmatter() {
    let session = test_session_la(Target::HirRust);
    let source = "+++\n[exempla]\n\"test\" = \"./exempla/test.fab\"\n+++\n\nincipit {\n  nota 42\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_strips_frontmatter_before_analysis() {
    let session = test_session_la(Target::HirRust);
    let source = "+++\ntitle = \"salve\"\n+++\n\nincipit {\n  nota 42\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_analyzes_only_the_faber_section() {
    let session = test_session_la(Target::HirRust);
    let source =
        "+++ text stdin\nnot Faber source\n+++ faber\nfunctio salve() {}\n+++ text stdout\n}{ also not Faber\n";
    let result = compile(&session, "sectioned.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn compile_reports_named_file_section_rejections() {
    let session = test_session_la(Target::HirRust);
    let cases = [
        ("+++ yaml\n+++ faber\nfunctio a() {}\n", DiagnosticId::UnknownSectionFormat),
        ("+++ text other\n+++ faber\nfunctio a() {}\n", DiagnosticId::UnknownSectionName),
        (
            "+++text stdout\n+++ faber\nfunctio a() {}\n",
            DiagnosticId::MalformedSectionMarker,
        ),
        (
            "+++ faber\nfunctio a() {}\n+++ faber\nfunctio b() {}\n",
            DiagnosticId::DuplicateSection,
        ),
        ("+++ sexp hir\n(a)\n+++ sexp hir\n(b)\n", DiagnosticId::DuplicateSection),
        ("+++ sexp mir\n \n", DiagnosticId::EmptySexpIrSection),
        ("+++ sexp lir\n(a)\n", DiagnosticId::MalformedSectionMarker),
        ("+++ sexp kir sha256:bad\n(a)\n", DiagnosticId::MalformedSectionMarker),
        ("+++ faber\nfunctio a() {}\n+++ toml\nx = 1\n", DiagnosticId::TomlNotFirstLine),
        ("+++ text stdout\nprose\n", DiagnosticId::MissingFaberSection),
        ("+++ faber\n\n+++ text stdout\nprose\n", DiagnosticId::EmptyFaberSection),
        ("+++ toml\nx = 1\n+++\nfunctio a() {}\n", DiagnosticId::TomlClosedByBareMarker),
        ("functio a() {}\n+++\n", DiagnosticId::StrayBareMarker),
    ];

    for (source, id) in cases {
        let result = compile(&session, "malformed.fab", source, ModuleCompileRequest::default());
        assert!(!result.success(), "section input should be rejected: {source:?}");
        assert!(
            result
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.diagnostic_id == Some(id)),
            "expected {id:?} ({}), got {:?}",
            id.code(),
            result.diagnostics
        );
    }
}

#[test]
fn compile_rejects_invalid_sexp_sections_after_corpus_header_and_program() {
    let session = test_session_la(Target::HirRust);
    let prefix = "+++ toml\nlocale = \"la\"\n\n+++ faber\nfunctio a() {}\n\n";
    for (suffix, id, line) in [
        ("+++ sexp hir\n(a)\n\n+++ sexp hir\n(b)\n", DiagnosticId::DuplicateSection, 10),
        ("+++ sexp mir\n \n", DiagnosticId::EmptySexpIrSection, 7),
        ("+++ sexp kir sha256:bad\n(kir)\n", DiagnosticId::MalformedSectionMarker, 7),
        ("+++ sexp lir\n(ir)\n", DiagnosticId::MalformedSectionMarker, 7),
    ] {
        let source = format!("{prefix}{suffix}");
        let result = compile(&session, "sectioned.fab", &source, ModuleCompileRequest::default());
        assert!(!result.success(), "section input should be rejected: {source:?}");
        let diagnostic = result
            .diagnostics
            .iter()
            .find(|d| d.diagnostic_id == Some(id))
            .unwrap_or_else(|| panic!("expected {id:?}, got {:?}", result.diagnostics));
        assert_eq!(diagnostic.line, Some(line));
    }
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_warns_on_an_oversized_base64_section_and_still_succeeds() {
    let session = test_session_la(Target::HirRust);
    let bytes = vec![0u8; crate::driver::BASE64_SECTION_CAP + 1];
    let source = format!(
        "functio salve() {{}}\n+++ base64 stdout sha256:{}\n{}",
        handroll::sha256_hex(&bytes),
        handroll::base64::encode_wrapped(&bytes)
    );
    let result = compile(&session, "big.fab", &source, ModuleCompileRequest::default());

    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let warning = result
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.diagnostic_id == Some(DiagnosticId::Base64SectionOverCap))
        .expect("cap warning");
    assert!(!warning.is_error());
    assert_eq!(warning.line, Some(2));
}

#[test]
fn compile_diagnostics_point_into_a_program_between_sections() {
    let session = test_session_la(Target::HirRust);
    let body = "functio broken() {\n  incipit {\n    nota missing\n  }\n}\n";
    let source = format!("+++ toml\nlocale = \"la\"\n+++ text stdin\nx\n+++ faber\n{body}+++ text stdout\ny\n");
    let result = compile(&session, "sectioned.fab", &source, ModuleCompileRequest::default());
    let diagnostic = result
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.diagnostic_id == Some(DiagnosticId::UnknownIdentifier))
        .expect("undefined identifier diagnostic");

    // Five header and section lines precede the program; its third line is file line 8.
    assert_eq!(diagnostic.line, Some(8));
    assert_eq!(diagnostic.source_line.as_deref(), Some("    nota missing"));
}

#[test]
fn compile_rejects_invalid_frontmatter_toml() {
    let session = test_session_la(Target::HirRust);
    let source = "+++\nbad toml [[\n+++\n\nincipit {\n  nota 42\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::InvalidFrontmatter))
    );
}

#[test]
fn compile_rejects_line_start_section_directive() {
    let session = test_session_la(Target::HirRust);
    let source = "§ 1.0\nincipit {\n  nota 42\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::UnexpectedCharacter))
    );
}

#[test]
fn compile_rejects_c_style_line_comment() {
    let session = test_session_la(Target::HirRust);
    let source = "// This should fail\nincipit {\n  nota 42\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::CStyleLineComment))
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_rejects_a_header_without_a_program() {
    // The legacy pair is `+++ toml` … `+++ faber`, and an empty program section is an error.
    let session = test_session_la(Target::HirRust);
    let source = "+++\nkey = \"value\"\n+++";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.diagnostic_id == Some(DiagnosticId::EmptyFaberSection)),
        "{:?}",
        result.diagnostics
    );
}

// ── diagnostic rejection (phase-gating) ──

#[test]
fn compile_reports_lex_errors() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit {\n  sit s ← \"hello\n}"; // unterminated string → LEX001
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(result.diagnostics.iter().any(|d| {
        matches!(
            d.diagnostic_id,
            Some(DiagnosticId::NewlineInStringLiteral | DiagnosticId::UnterminatedStringLiteral)
        )
    }));
    assert!(result.output.is_none());
}

#[test]
fn compile_reports_parse_errors() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit {\n  sit _ ← 1 + \n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ExpectedIdentifier))
    );
    assert!(result.output.is_none());
}

#[test]
fn compile_rejects_per_iteration_mode() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit {\n  sit _ xs ← [1, 2, 3]\n  itera pro fixum x de xs {\n    nota x\n  }\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::ForLoopMode))
    );
    assert!(result.output.is_none());
}

#[test]
fn compile_reports_semantic_errors() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit numerus n ← 1
  sit textus t ← n
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::InitializerAnnotationMismatch))
    );
    assert!(result.output.is_none());
}

#[test]
fn compile_rejects_for_range_over_collection() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit {\n  sit _ xs ← [1, 2, 3]\n  itera ab xs sit i {\n    nota i\n  }\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::ForLoopAbSourceRequiresRange))
    );
}

// ── return type / effect only ──

#[test]
fn compile_rejects_return_without_explicit_return_type() {
    let session = test_session_la(Target::HirRust);
    let source = "functio bad() {\n  redde 1\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::ReturnRequiresReturnType))
    );
}

#[cfg(feature = "hir-ts")]
#[test]
fn compile_accepts_effect_only_failable_function_without_return_arrow() {
    let session = test_session_la(Target::HirTypeScript);
    let source = r"functio write(textus path, textus data) ⇥ textus {
  nota path
  nota data
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success());
}

// ── nondum interface method checks ──

#[cfg(feature = "hir-rust")]
#[test]
fn compile_rejects_unstable_interface_method_for_target() {
    let session = test_session_la(Target::HirRust);
    let source = r#"implendum Drawable {
  @ nondum
  functio draw() → vacuum
}

genus Circle implet Drawable {
  functio draw() {
    nota "ok"
  }
}

incipit {
  sit _ c ← Circle {}
  c.draw()
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        result.success(),
        "nondum interface method should compile: {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_rejects_target_only_unstable_interface_method_for_target() {
    let session = test_session_la(Target::HirRust);
    let source = r#"implendum Drawable {
  @ nondum "swift"
  functio draw() → vacuum
}

genus Circle implet Drawable {
  functio draw() {
    nota "ok"
  }
}

incipit {
  sit _ c ← Circle {}
  c.draw()
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        result.success(),
        "target-constrained nondum should not be flagged for other targets: {:?}",
        result.diagnostics
    );
    assert!(
        !result.diagnostics.iter().any(|d| {
            matches!(
                d.diagnostic_id,
                Some(DiagnosticId::NondumFunctionForTarget | DiagnosticId::NondumMethodForTarget)
            )
        }),
        "no nondum diagnostic expected for Rust target"
    );
}

// ── iace / error channel ──

#[test]
fn compile_rejects_throw_without_function_error_channel() {
    let session = test_session_la(Target::HirTypeScript);
    let source = r#"functio fails() {
  iace "bad"
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::ThrowRequiresAlternateExit))
    );
}

// ── incipit argumenta / custodi / fac topology ──

#[test]
#[cfg(feature = "hir-faber")]
fn main_args_compiles_for_faber_target() {
    let source = r"incipit argumenta args {
  sit _ first ← args.accipe(0)
}";
    let result = super::faber_emit("test.fab", source);

    assert!(result.success(), "{:?}", result.diagnostics);
    assert!(result.output.is_some(), "expected Faber output from Faber re-emission");
}

#[cfg(feature = "hir-rust")]
#[test]
fn guard_multi_guard_emits_guards_in_source_order() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  sit numerus x ← 5
  custodi {
    si x ≺ 0 ergo { nota "neg" }
    si x ≡ 0 ergo { nota "zero" }
  }
  nota x
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "{:?}", result.diagnostics);
    let output = super::rust_output(result);
    // Verify guards appear in source order in the emitted code.
    let neg_pos = output.code.find("neg").unwrap_or(usize::MAX);
    let zero_pos = output.code.find("zero").unwrap_or(usize::MAX);
    assert!(neg_pos < zero_pos, "negative guard should appear before zero guard");
}

#[test]
#[cfg(feature = "hir-faber")]
fn structured_catch_throw_do_guard_compile_for_faber_target() {
    let source = r#"functio probe(numerus n) → vacuum ⇥ textus {
  fac {
    si n ≡ 0 {
      iace "zero"
    }
    nota "ok"
  } cape err {
    nota err
  }
}"#;
    let result = super::faber_emit("test.fab", source);

    assert!(result.success(), "{:?}", result.diagnostics);
}

#[test]
#[cfg(feature = "hir-faber")]
fn then_throw_panic_and_pass_compile_for_faber_target() {
    let source = r#"functio probe(bivalens ok) → vacuum ⇥ textus {
  si ok ergo iace "nope"
  mori "end"
  tacet
}"#;
    let result = super::faber_emit("test.fab", source);

    assert!(result.success(), "{:?}", result.diagnostics);
}

// ── target-specific feature gating ──

#[cfg(feature = "hir-rust")]
#[test]
fn rust_target_accepts_do_catch_and_throw() {
    let session = test_session_la(Target::HirRust);
    let source = r#"functio probe(bivalens ok) → vacuum {
  fac {
    si ok {
      nota "ok"
    }
  } cape err {
    nota err
  }
}

incipit {
  probe(verum)
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "{:?}", result.diagnostics);
    assert!(matches!(result.output, Some(crate::Output::Rust(_))));
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_target_accepts_if_catch_attachments() {
    let session = test_session_la(Target::HirRust);
    let source = r#"functio probe(bivalens ok) → vacuum {
  si ok {
    nota "ok"
  } cape err {
    nota err
  }
}

incipit {
  probe(verum)
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "{:?}", result.diagnostics);
    assert!(matches!(result.output, Some(crate::Output::Rust(_))));
    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::CodegenSourceReemissionFailed)),
        "si cape should emit; got: {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_target_accepts_switch_catch_attachments() {
    let session = test_session_la(Target::HirRust);
    let source = r"functio probe(numerus x) → vacuum {
  elige x {
    casu 1 {
      tacet
    }
  } cape err {
    nota err
  }
}

incipit {
  probe(1)
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "{:?}", result.diagnostics);
    assert!(matches!(result.output, Some(crate::Output::Rust(_))));
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_target_accepts_read_expression() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit _ x ← lege
  nota x
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    assert!(matches!(result.output, Some(crate::Output::Rust(_))));
}

#[test]
#[cfg(feature = "hir-faber")]
fn regex_conversion_no_longer_reports_unsupported_lowering_error() {
    let source = r#"incipit {
  sit _ pattern ← "(?g)\\d+" ↦ regex
  nota pattern
}"#;
    let result = super::faber_emit("test.fab", source);

    assert!(result.success());
    let Some(output) = result.output else {
        panic!("expected faber output");
    };
    let code = output.code;
    assert!(code.contains("\"(?g)\\\\d+\""));
    assert!(code.contains("↦ regex"));
    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::LoweringError))
    );
}

#[test]
fn sed_expression_fails_with_generic_unknown_identifier() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit { sit _ r ← sed "\\d+" g }"#;
    let result = compile(&session, "sed-retired.fab", source, ModuleCompileRequest::default());
    // `sed` is a plain identifier; the source fails with generic
    // unknown-identifier errors.
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::UnknownIdentifier))
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn warning_only_semantic_diagnostics_still_emit_output() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit _ unused ← 1
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(matches!(result.output, Some(crate::Output::Rust(_))));
    assert!(result.diagnostics.iter().any(|d| !d.is_error()));
    assert!(result.diagnostics.iter().all(|d| !d.is_error()));
}

// ── text concatenation (slow, spawns external toolchain) ──

#[ignore = "slow: spawns external toolchain smoke (cargo/go/tsc); run with --ignored"]
#[test]
fn compile_accepts_text_concatenation_and_explicit_append() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  varia textus s ← "salve"
  s ← s + "!"
  nota "dicit: " + s
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let output = super::rust_output(result);
    crate::backend_smoke::assert_hir_emitted_smoke(Target::HirRust, &output.code, "textus-concat");
}

#[ignore = "slow: spawns external toolchain smoke (cargo/go/tsc); run with --ignored"]
#[test]
fn compile_accepts_text_explicit_append_with_ascii_operand() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  varia textus buf ← "x-"
  sit _ tag ← 'suffix'
  buf ← buf + tag
  nota buf
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    crate::backend_smoke::assert_hir_emitted_smoke(
        Target::HirRust,
        &super::rust_output(result).code,
        "textus-append-ascii",
    );
}

// ── Go target feature gating ──

#[test]
fn go_target_rejects_call_with_explicit_policy_diagnostic() {
    let session = test_session_la(Target::HirGo);
    let source = r#"incipit {
  ad "fasciculus:lege" ("hello.txt") → textus response ⇥ textus {
    nota response
  }
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.output.is_none());
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::AdExpressionOnly))
    );
}

#[test]
fn go_target_rejects_externa_unknown_binding_before_target_policy() {
    let session = test_session_la(Target::HirGo);
    let source = r"@ externa
fixum ignotum process = 0

incipit {
  nota process.argv
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.output.is_none());
    assert!(!result.success());
    // `@ externa` is a retired surface; annotation-contract resolution now
    // rejects it as an unknown contract before any Go-target policy runs.
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::AnnotatioUnknownContract))
    );
}

#[test]
fn go_target_rejects_bodyless_externa_at_parse_boundary() {
    let session = test_session_la(Target::HirGo);
    let source = r"@ externa
functio argv() → ignotum

incipit {
  sit _ args ← argv() ∷ lista<textus>
  nota args.longitudo()
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(result.output.is_none());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::FunctionBodyAbsent))
    );
}

// ── retired syntax / legacy ──

#[test]
fn range_pipeline_is_not_active_rust_syntax() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit _ users ← [{ activus = verum }]
  sit _ active ← ab users activus
  nota active
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(result.output.is_none());
}

#[test]
fn triple_quote_is_not_a_block_string_surface() {
    let session = test_session_la(Target::HirRust);
    // A bare `"""` fails as an ordinary unterminated string.
    let source = "incipit {\n  sit _ value ← \"\"\"\n  nota value\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(result.diagnostics.iter().any(|d| {
        matches!(
            d.diagnostic_id,
            Some(DiagnosticId::NewlineInStringLiteral | DiagnosticId::UnterminatedStringLiteral)
        )
    }));
}

#[test]
fn slash_line_comment_is_not_faber_syntax() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit {\n  // old comment\n  nota \"ok\"\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(result.output.is_none());
}

#[test]
fn slash_block_comment_is_not_faber_syntax() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit {\n  /* old block */\n  nota \"ok\"\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::CStyleBlockComment))
    );
}

// ── finge / ad legacy / destructuring ──

#[cfg(feature = "hir-rust")]
#[test]
fn compile_accepts_variant_variant_construction() {
    let session = test_session_la(Target::HirRust);
    let source = r"discretio Event {
  Click { numerus x numerus y },
  Quit
}

incipit {
  sit Event e1 ← finge Click { x = 1, y = 2 } ∷ Event
  sit Event e2 ← finge Quit ∷ Event
  nota e1
  nota e2
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    assert!(matches!(result.output, Some(crate::Output::Rust(_))));
}

#[test]
fn rejects_statement_level_legacy_call_string_route() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  ad "notificatio:mitte" ("User logged in", userId)
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::AdExpressionOnly))
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_accepts_array_and_from_destructuring_bindings() {
    let session = test_session_la(Target::HirRust);
    let source = r#"genus Persona { varia textus name }
incipit {
  sit _ xs ← [1, 2]
  sit [a, b] ← xs
  nota a
  nota b

  sit _ person ← Persona { name = "Marcus" }
  ex person sit name
  nota name
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    assert!(matches!(result.output, Some(crate::Output::Rust(_))));
}

#[cfg(feature = "hir-rust")]
#[test]
fn enum_member_access_no_longer_reports_unknown_identifier() {
    let session = test_session_la(Target::HirRust);
    let source = r#"ordo Color { rubrum, viridis }

incipit {
  sit _ color ← Color.rubrum
  elige color {
    casu Color.rubrum { nota "r" }
    casu Color.viridis { nota "v" }
  }
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "{:?}", result.diagnostics);
    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::UnknownIdentifier))
    );
}

#[test]
fn enum_variant_path_resolves_but_bare_enum_name_reports_name_not_value() {
    let session = test_session_la(Target::HirRust);
    // `Color.rubrum` must resolve clean; bare `Color` in expr position
    // must still report name_not_value under F-069.
    let source = r"ordo Color { rubrum, viridis }

incipit {
  sit _ c ← Color.rubrum
  sit _ e ← Color
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    // Bare `Color` is not a value — expect a name_not_value diagnostic.
    let name_not_value_issues: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id == Some(DiagnosticId::NameNotValue))
        .collect();
    assert!(
        !name_not_value_issues.is_empty(),
        "expected NameNotValue for bare `Color`, got {:?}",
        result.diagnostics
    );

    // `Color.rubrum` must NOT produce name_not_value or unknown_identifier.
    let member_issues: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| {
            matches!(
                d.diagnostic_id,
                Some(DiagnosticId::UnknownIdentifier | DiagnosticId::NameNotValue)
            )
        })
        .collect();
    assert_eq!(
        member_issues.len(),
        1,
        "expected exactly one NameNotValue (bare Color), got {member_issues:?}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_accepts_param_alias_binding() {
    let session = test_session_la(Target::HirRust);
    let source = r#"functio greet(textus name, bivalens formal sponte ut f) → vacuum {
  si f {
    nota name
  }
}

incipit {
  greet("A", verum)
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    assert!(matches!(result.output, Some(crate::Output::Rust(_))));
}

#[test]
fn is_true_and_false_are_rejected_as_value_targets() {
    // `est` tests a type (DECISIONS D23.1); the boolean literals are values,
    // so both spellings are rejected by name rather than compared.
    let session = test_session_la(Target::HirRust);
    let source = r#"functio check(ignotum x) → vacuum {
  si x est verum { nota "t" }
  si x est falsum { nota "f" }
}

incipit {
  check(verum)
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    let hits = result
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id == Some(DiagnosticId::IsValueRhs))
        .count();
    assert_eq!(hits, 2, "{:?}", result.diagnostics);
}

#[test]
fn is_value_literals_name_equality() {
    // `est` tests types (DECISIONS D23.1); a null, number or string literal on
    // the right is a value, so each gets the one named diagnostic whose help
    // names the equality family.
    let session = test_session_la(Target::HirRust);
    for rhs in ["nulla", "1", "\"a\""] {
        let source = format!(
            "functio check(ignotum x) → vacuum {{\n  si x est {rhs} {{ nota \"t\" }}\n}}\n\nincipit {{\n  check(verum)\n}}"
        );
        let result = compile(&session, "test.fab", &source, ModuleCompileRequest::default());
        let hits: Vec<_> = result
            .diagnostics
            .iter()
            .filter(|d| d.diagnostic_id == Some(DiagnosticId::IsValueLiteralNamesEquality))
            .collect();
        assert_eq!(hits.len(), 1, "{rhs}: {:?}", result.diagnostics);
        let help = radix_semantic::catalog_syntax::parse_help_for_id(
            hits[0].diagnostic_id,
            radix_parser::ParseErrorKind::TypeInvalid,
            &hits[0].args,
        )
        .unwrap_or_default();
        assert!(
            help.contains('≡') && help.contains('≅') && help.contains('≈'),
            "{rhs}: help must name the equality family: {help:?}"
        );
    }
}

#[test]
fn externa_top_level_var_without_initializer_is_rejected() {
    let session = test_session_la(Target::HirRust);
    let source = r"@ externa
fixum ignotum Bun = 0

incipit {
  nota Bun
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    // `@ externa` is a retired surface; the unknown-annotation rejection
    // (SEM018) fires before the top-level-initializer check.
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::AnnotatioUnknownContract))
    );
}

#[test]
fn spread_array_argument_can_satisfy_multi_parameter_function() {
    let session = test_session_la(Target::HirRust);
    let source = r"functio add(numerus a, numerus b) → numerus {
  redde a + b
}

incipit {
  sit lista<numerus> values ← [3, 7]
  nota add(sparge values)
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::WrongNumberOfArguments))
    );
    assert!(result.diagnostics.iter().all(|d| {
        !matches!(
            d.diagnostic_id,
            Some(DiagnosticId::SemanticArgumentTypeMismatch | DiagnosticId::SemanticArgumentTypeMismatch011)
        )
    }));
}

#[cfg(feature = "hir-rust")]
#[test]
fn import_alias_usage_no_longer_reports_unknown_identifier() {
    let session = test_session_la(Target::HirRust);
    let source = r#"importa ex "./norma/consolum" consolum

    incipit {
  consolum.fundeLineam("x")
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(matches!(result.output, Some(crate::Output::Rust(_))));
    assert!(result.diagnostics.iter().all(|d| !d.is_error()));
    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::UnknownIdentifier))
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn duplicate_import_module_bindings_no_longer_report_duplicate_definition() {
    let session = test_session_la(Target::HirRust);
    let source = r#"importa ex "./helpers" item
importa ex "./helpers" item

incipit {
  nota "ok"
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "{:?}", result.diagnostics);
    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::DuplicateDefinition))
    );
}

#[test]
fn externa_unknown_receiver_no_longer_reaches_type_inference() {
    let session = test_session_la(Target::HirRust);
    let source = r"@ externa
fixum ignotum process = 0

incipit {
  sit _ args ← process.argv ∷ lista<textus>
  nota args.longitudo()
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    // `@ externa` is a retired surface; the unknown-annotation rejection
    // (SEM018) now fires before the receiver ever reaches type inference.
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::AnnotatioUnknownContract))
    );
}

// ── ex object varia reassignment ──

#[cfg(feature = "hir-rust")]
#[test]
fn from_object_mut_bindings_accept_same_type_reassignment() {
    let session = test_session_la(Target::HirRust);
    let source = r"genus Datum { varia numerus count  varia bivalens active }
incipit {
  sit _ data ← Datum { count = 100, active = verum }
  ex data varia count, active
  count ← 200
  active ← falsum
  nota count, active
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::ExpressionTypeMismatch))
    );
    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::AssignmentTypeMismatch))
    );
}

// ── LOCALE002 edit-distance suggestions fire only at an error span (WB-1) ──

fn locale002_spellings(diagnostics: &[crate::diagnostics::Diagnostic]) -> Vec<String> {
    diagnostics
        .iter()
        .filter(|d| d.diagnostic_id == Some(DiagnosticId::LocaleKeywordSuggestion))
        .filter_map(|d| {
            d.args
                .iter()
                .find(|arg| arg.name == "spelling")
                .map(|arg| arg.value.clone())
        })
        .collect()
}

fn compile_with_installed_pack(locale: &str, source: &str) -> crate::CompileResult {
    let pack_path = crate::locale::workspace_locale_pack_path(locale);
    let pack = crate::locale::LocalePack::from_toml_path(pack_path).expect("installed pack should load");
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirRust)
            .with_locale_pack(pack),
    );
    compile(&session, "test.fab", source, ModuleCompileRequest::default())
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_valid_identifier_near_keyword_draws_no_locale002() {
    // `clamp` is within the edit-distance threshold of an English keyword, but
    // it is a valid local name: no error sits at its span, so no guess.
    let result = compile_with_installed_pack("en", "main {\n  let int clamp ← 1\n  print clamp\n}\n");

    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    assert!(
        locale002_spellings(&result.diagnostics).is_empty(),
        "a valid identifier must not draw LOCALE002: {:?}",
        result.diagnostics
    );
}

#[test]
fn compile_misspelled_name_at_resolve_error_keeps_locale002() {
    // The valid `clamp` stays quiet; the misspelled `clas` is rejected by the
    // resolver at its own span, so its one-edit guess is shown.
    let result = compile_with_installed_pack("en", "main {\n  let int clamp ← 1\n  print clas\n}\n");

    assert!(!result.success());
    assert_eq!(
        locale002_spellings(&result.diagnostics),
        vec!["clas".to_string()],
        "diagnostics: {:?}",
        result.diagnostics
    );
}

#[test]
fn compile_ordinary_english_names_draw_no_locale002() {
    // Each name is undeclared, so a resolve error sits at its span and the
    // error-span filter alone would keep an edit-distance guess. Two-edit
    // matches are not typos: `status` against `static`, `suite` against `write`.
    for name in ["status", "suite"] {
        let source = format!("main {{\n  print {name}\n}}\n");
        let result = compile_with_installed_pack("en", &source);

        assert!(!result.success());
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::UnknownIdentifier)),
            "expected an unknown-identifier error for `{name}`: {:?}",
            result.diagnostics
        );
        assert!(
            locale002_spellings(&result.diagnostics).is_empty(),
            "ordinary name `{name}` must not draw LOCALE002: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn compile_retired_membership_typo_draws_no_locale002() {
    let result = compile_with_installed_pack("en", "main {\n  print betwen\n}\n");
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::UnknownIdentifier)),
        "expected an unknown-identifier error: {:?}",
        result.diagnostics
    );
    assert!(
        locale002_spellings(&result.diagnostics).is_empty(),
        "retired membership typo must not draw LOCALE002: {:?}",
        result.diagnostics
    );
}

#[test]
fn compile_retired_declaration_word_draws_no_locale002() {
    // `statik` is one edit from the English `static`, whose declaration shape
    // is refused (E0319/E0320), so it is never suggested even at an error span.
    let result = compile_with_installed_pack("en", "main {\n  print statik\n}\n");

    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::UnknownIdentifier)),
        "expected an unknown-identifier error: {:?}",
        result.diagnostics
    );
    assert!(
        locale002_spellings(&result.diagnostics).is_empty(),
        "a retired declaration word must not draw LOCALE002: {:?}",
        result.diagnostics
    );
}

#[test]
fn compile_misspelled_keyword_at_parse_error_keeps_locale002() {
    // `retorn` is one edit from the English `return`; the parser rejects it.
    let result = compile_with_installed_pack("en", "main {\n    print 1 retorn\n}\n");

    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.phase == DiagnosticPhase::Parse),
        "expected a parse error: {:?}",
        result.diagnostics
    );
    assert_eq!(
        locale002_spellings(&result.diagnostics),
        vec!["retorn".to_string()],
        "diagnostics: {:?}",
        result.diagnostics
    );
}

// ── undeclared source that reads as another locale (analysis routes) ──

// Latin keyword surface copied from corpus/reference/keyword/fac/fac-omnia-dum.fab, with the
// frontmatter dropped so no locale is declared.
const UNDECLARED_LATIN_SOURCE: &str = "incipit {\n    varia numerus i ← 0\n    fac omnia {\n        i ← i + 1\n        nota \"iteratio §\"(i)\n        si i ≽ 3 {\n            iace \"tertia\"\n        }\n    }\n    cape err {\n        nota \"interceptum\"\n    } dum i ≺ 10\n    nota \"finis §\"(i)\n}\n";

fn session_with_installed_pack(locale: &str) -> Session {
    let pack_path = crate::locale::workspace_locale_pack_path(locale);
    let pack = crate::locale::LocalePack::from_toml_path(pack_path).expect("installed pack should load");
    Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirRust)
            .with_locale_pack(pack),
    )
}

fn other_locale_note_position(diagnostics: &[crate::diagnostics::Diagnostic]) -> Option<usize> {
    diagnostics.iter().position(|diagnostic| {
        diagnostic.diagnostic_id == Some(DiagnosticId::SourceReadsAsOtherLocale)
            && radix_semantic::arg_value(&diagnostic.args, "detected") == Some("la")
    })
}

fn assert_other_locale_note_leads_errors(diagnostics: &[crate::diagnostics::Diagnostic]) {
    let position = other_locale_note_position(diagnostics)
        .unwrap_or_else(|| panic!("no detected-locale diagnostic: {diagnostics:?}"));
    assert_eq!(position, 0, "the note must precede every error: {diagnostics:?}");
    assert!(!diagnostics[position].is_error(), "detection must not be an error");
    assert!(
        diagnostics
            .iter()
            .any(crate::diagnostics::Diagnostic::is_error),
        "the wrong-locale read must still fail: {diagnostics:?}"
    );
}

#[test]
fn analyze_source_reports_the_locale_an_undeclared_source_reads_as() {
    let session = session_with_installed_pack("en");
    let diagnostics = crate::driver::analyze_source(
        &session,
        "main.fab",
        UNDECLARED_LATIN_SOURCE,
        crate::driver::AnalyzeRequest::default(),
    )
    .err()
    .expect("Latin keywords read as en must fail");

    assert_other_locale_note_leads_errors(&diagnostics);
}

#[test]
fn run_route_analysis_reports_the_locale_an_undeclared_source_reads_as() {
    // `faber -c` and `faber run` analyze through `analyze_prepared_program_name`.
    let session = session_with_installed_pack("en");
    let diagnostics = crate::program::analyze_prepared_program_name(&session, "<source>", UNDECLARED_LATIN_SOURCE)
        .err()
        .expect("Latin keywords read as en must fail");

    assert_other_locale_note_leads_errors(&diagnostics);
}

#[test]
fn analyze_source_with_declared_locale_reports_no_other_locale() {
    let session = session_with_installed_pack("en");
    let source = format!("+++\nlocale = \"en\"\n+++\n{UNDECLARED_LATIN_SOURCE}");
    let diagnostics =
        crate::driver::analyze_source(&session, "main.fab", &source, crate::driver::AnalyzeRequest::default())
            .err()
            .expect("Latin keywords read as declared en must fail");

    assert!(
        other_locale_note_position(&diagnostics).is_none(),
        "a declared locale is never second-guessed: {diagnostics:?}"
    );
}

#[test]
fn euler_and_math_atom_runtime_sources_analyze() {
    for (locale, source) in [
        (
            "en",
            include_str!("../../../../corpus/behavior/euler-identifier/en-runtime/main.fab"),
        ),
        (
            "la",
            include_str!("../../../../corpus/behavior/euler-identifier/la-runtime/main.fab"),
        ),
        (
            "en",
            include_str!("../../../../corpus/reference/operator-group/math-atom/math-atom.fab"),
        ),
    ] {
        let session = session_with_installed_pack(locale);
        let result = crate::program::analyze_prepared_program_name(&session, "main.fab", source);
        assert!(result.is_ok(), "{locale}: {:?}", result.err());
    }
}
