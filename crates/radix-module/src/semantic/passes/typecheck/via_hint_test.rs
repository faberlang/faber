//! D11.9 `via` convert-hint clause: routing and diagnostics.
//!
//! Contract: a convert hint is a `via` clause after the `↦` target
//! (`x ↦ u32 via hex`). Every hint routes to its conversion row, the pre-D11.9
//! spellings (a further type argument, a bracketed tail) are parse errors that
//! point at the clause, and misuse of the clause itself (unknown hint, a target
//! that takes none) is a structured error.

use crate::diagnostics::DiagnosticId;
use crate::driver::AnalyzeRequest;
use crate::hir::{HirExpressionKind, HirStatementKind};
use crate::{Compiler, Config, Output, Target};

fn pack(id: &str) -> crate::locale::LocalePack {
    crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(id))
        .unwrap_or_else(|err| panic!("installed {id} pack should load: {err:?}"))
}

fn latin_config() -> Config {
    Config::default()
        .with_latin_locale()
        .with_target(Target::HirRust)
}

fn english_config() -> Config {
    Config::new().with_locale_pack(pack("en"))
}

/// Compile with `config`, asserting success, and return the generated Rust.
fn rust_code(config: Config, source: &str) -> String {
    let result = Compiler::new(config).compile_str("test.fab", source);
    assert!(result.success(), "diagnostics for {source:?}: {:?}", result.diagnostics);
    match result.output {
        Some(Output::Rust(rust)) => rust.code,
        _ => panic!("expected Rust output for {source:?}"),
    }
}

fn diagnostics_with(config: Config, source: &str) -> Vec<crate::Diagnostic> {
    let session = crate::driver::Session::new(config);
    match crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default()) {
        Ok(unit) => unit.diagnostics,
        Err(diagnostics) => diagnostics,
    }
}

fn has_id(diagnostics: &[crate::Diagnostic], id: DiagnosticId) -> bool {
    diagnostics
        .iter()
        .any(|diagnostic| diagnostic.is_error() && diagnostic.diagnostic_id == Some(id))
}

fn assert_id(diagnostics: &[crate::Diagnostic], id: DiagnosticId) {
    assert!(has_id(diagnostics, id), "expected error {id:?}, got: {diagnostics:?}");
}

/// Target type and hint symbols of each conversion initializer of the entry
/// block, in source order (a conversion chain reports outermost first).
fn entry_conversions(source: &str) -> Vec<(String, Vec<String>)> {
    let session = crate::driver::Session::new(latin_config());
    let unit = crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default()).expect("analyze");
    assert!(
        !unit
            .diagnostics
            .iter()
            .any(radix_diagnostics::Diagnostic::is_error),
        "diagnostics: {:?}",
        unit.diagnostics
    );
    let entry = unit.hir.entry.as_ref().expect("incipit");
    let mut found = Vec::new();
    for stmt in &entry.statements {
        let HirStatementKind::Local(local) = &stmt.kind else {
            continue;
        };
        let mut node = local.init.as_ref();
        while let Some(expr) = node {
            let HirExpressionKind::Conversion { source, target, params, .. } = &expr.kind else {
                break;
            };
            let crate::hir::HirConversionTarget::Type(ty) = target;
            let target = format!("{:?}", unit.types.get(*ty));
            let hints = params
                .iter()
                .map(|param| unit.interner.resolve(*param).to_owned())
                .collect();
            found.push((target, hints));
            node = Some(source);
        }
    }
    found
}

/// One hint row: the same program written with the retired second type
/// argument and with the `via` clause. `{}` marks the conversion body.
struct Row {
    name: &'static str,
    frame: &'static str,
    legacy: &'static str,
    via: &'static str,
}

const ROWS: &[Row] = &[
    Row {
        name: "hex",
        frame: "functio f(textus s) → i32 {{ redde s {} ⊥ 0 }}",
        legacy: "↦ numerus<i32, hex>",
        via: "↦ i32 via hex",
    },
    Row {
        name: "bin",
        frame: "functio f(textus s) → u8 {{ redde s {} ⊥ 0 }}",
        legacy: "↦ numerus<u8, bin>",
        via: "↦ u8 via bin",
    },
    Row {
        name: "oct",
        frame: "functio f(textus s) → i32 {{ redde s {} ⊥ 0 }}",
        legacy: "↦ numerus<i32, oct>",
        via: "↦ i32 via oct",
    },
    Row {
        name: "be",
        frame: "incipit {{ sit _ v ← |de ad be ef|[0‥4] {} }}",
        legacy: "↦ numerus<u32, be>",
        via: "↦ u32 via be",
    },
    Row {
        name: "le",
        frame: "incipit {{ sit _ v ← |de ad be ef|[0‥4] {} }}",
        legacy: "↦ numerus<u32, le>",
        via: "↦ u32 via le",
    },
    Row {
        name: "be float",
        frame: "incipit {{ sit _ v ← |3f 80 00 00|[0‥4] {} }}",
        legacy: "↦ fractus<f32, be>",
        via: "↦ f32 via be",
    },
    Row {
        name: "le float",
        frame: "incipit {{ sit _ v ← |00 00 80 3f|[0‥4] {} }}",
        legacy: "↦ fractus<f32, le>",
        via: "↦ f32 via le",
    },
    Row {
        name: "code read",
        frame: "functio f(littera c) → u32 {{ redde c {} }}",
        legacy: "↦ numerus<u32, code>",
        via: "↦ u32 via code",
    },
    Row {
        name: "code build",
        frame: "functio f(numerus n) → littera {{ redde n {} ⊥ '?' }}",
        legacy: "↦ littera<code>",
        via: "↦ littera via code",
    },
    Row {
        name: "ascii hex",
        frame: "functio f(u32 n) → ascii<magnitudo 8> {{ redde n {} ⊥ '--' }}",
        legacy: "↦ ascii<8, hex>",
        via: "↦ ascii<magnitudo 8> via hex",
    },
    Row {
        name: "ascii bin",
        frame: "functio f(u8 n) → ascii<magnitudo 8> {{ redde n {} ⊥ '--' }}",
        legacy: "↦ ascii<8, bin>",
        via: "↦ ascii<magnitudo 8> via bin",
    },
    Row {
        name: "ascii oct",
        frame: "functio f(u16 n) → ascii<magnitudo 8> {{ redde n {} ⊥ '--' }}",
        legacy: "↦ ascii<8, oct>",
        via: "↦ ascii<magnitudo 8> via oct",
    },
    Row {
        name: "ascii solved hole",
        frame: "incipit {{ sit _ v ← 255 {} }}",
        legacy: "↦ ascii<_, hex>",
        via: "↦ ascii<magnitudo _> via hex",
    },
];

fn splice(frame: &str, conversion: &str) -> String {
    frame
        .replacen("{}", conversion, 1)
        .replace("{{", "{")
        .replace("}}", "}")
}

#[cfg(feature = "hir-rust")]
#[test]
fn every_hint_row_compiles_through_the_via_clause() {
    for row in ROWS {
        let source = splice(row.frame, row.via);
        let code = rust_code(latin_config(), &source);
        assert!(!code.is_empty(), "row {}: {source}", row.name);
    }
}

#[test]
fn every_retired_type_argument_spelling_is_rejected_pointing_at_the_clause() {
    for row in ROWS {
        // The wrapped numeric heads are rejected whole (N7d); the other scalar
        // heads keep the hint diagnostic.
        let id = if row.legacy.starts_with("↦ numerus<") || row.legacy.starts_with("↦ fractus<") {
            DiagnosticId::NumericWrapperRetired
        } else {
            DiagnosticId::ConversionHintTypeArgument
        };
        assert_id(&diagnostics_with(latin_config(), &splice(row.frame, row.legacy)), id);
    }
}

#[test]
fn the_retired_type_argument_is_rejected_under_the_english_surface() {
    for source in [
        "fn f(string s) → i32 { return s ↦ int<i32, hex> ⊥ 0 }",
        "fn f(u32 n) → f32 { return n ↦ float<f32, Bits> }",
        "fn f(char c) → u32 { return c ↦ int<u32, code> }",
    ] {
        assert_id(&diagnostics_with(english_config(), source), DiagnosticId::NumericWrapperRetired);
    }
    assert_id(
        &diagnostics_with(english_config(), "fn f(char c) → char { return c ↦ char<code> ⊥ '?' }"),
        DiagnosticId::ConversionHintTypeArgument,
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn every_hint_routes_under_the_english_surface() {
    for source in [
        "fn f(string s) → i32 { return s ↦ i32 via hex ⊥ 0 }",
        "fn f(char c) → u32 { return c ↦ u32 via code }",
        "main { let _ v ← |de ad be ef|[0‥4] ↦ u32 via be }",
    ] {
        let _ = rust_code(english_config(), source);
    }
}

#[test]
fn the_conversion_node_carries_the_via_hint() {
    let via = entry_conversions(
        r#"incipit {
    sit _ a ← "ff" ↦ i32 via hex
    sit littera big ← 'A'
    sit _ b ← big ↦ u32 via code
}"#,
    );
    let hints: Vec<_> = via.iter().map(|(_, hints)| hints.clone()).collect();
    assert_eq!(hints, vec![vec!["hex".to_owned()], vec!["code".to_owned()]]);
}

#[test]
fn via_bits_is_the_retirement_diagnostic_not_a_hint() {
    assert_id(
        &diagnostics_with(latin_config(), "incipit { sit u16 n ← 15360\n sit _ x ← n ↦ f16 via Bits }"),
        DiagnosticId::ConversionViaBitsRetired,
    );
}

#[test]
fn a_plain_conversion_carries_no_hint() {
    let hints = entry_conversions(r#"incipit { sit _ a ← "22" ↦ numerus }"#);
    assert_eq!(hints.len(), 1);
    assert!(hints[0].1.is_empty());
}

#[cfg(feature = "hir-rust")]
#[test]
fn the_default_binds_after_the_via_clause() {
    let code = rust_code(latin_config(), r"functio f(textus s) → i32 { redde s ↦ i32 via hex ⊥ 7 }");
    assert!(code.contains('7'), "{code}");
}

#[test]
fn chained_conversions_carry_one_hint_per_hop() {
    let via =
        entry_conversions("incipit { sit lista<b8> b ← |3c 00|\n sit _ x ← b[0‥2] ↦ u16 via le ↦ b16 ↦ f16 ↦ f32 }");
    let hints: Vec<_> = via.iter().map(|(_, hints)| hints.clone()).collect();
    assert_eq!(
        hints,
        vec![
            Vec::<String>::new(),
            Vec::<String>::new(),
            Vec::<String>::new(),
            vec!["le".to_owned()]
        ],
        "outermost hop first: the last hop has no hint"
    );
}

#[test]
fn existing_pair_rules_still_reject_through_the_via_clause() {
    // The clause changes the spelling, not the rows: a wrong pair fails with
    // the same structured issue it failed with as a type argument.
    assert_id(
        &diagnostics_with(latin_config(), "functio f(u16 n) → f32 { redde n ↦ f32 via Bits }"),
        DiagnosticId::ConversionViaBitsRetired,
    );
    assert_id(
        &diagnostics_with(latin_config(), "functio f(textus s) → u32 { redde s ↦ u32 via code }"),
        DiagnosticId::CodeHintPairMismatch,
    );
}

#[test]
fn an_unknown_hint_after_via_is_a_structured_error() {
    assert_id(
        &diagnostics_with(latin_config(), "functio f(textus s) → i32 { redde s ↦ i32 via Hexx }"),
        DiagnosticId::ConversionViaUnknownHint,
    );
}

#[test]
fn title_case_policy_word_is_rejected_as_unknown_hint() {
    for (source, hint) in [
        ("fn f(f64 x) → int { return x ↦ int via Floor }", "Floor"),
        ("fn f(f64 x) → int { return x ↦ int via Ceil }", "Ceil"),
        ("fn f(f64 x) → int { return x ↦ int via Trunc }", "Trunc"),
        ("fn f(f64 x) → int { return x ↦ int via HalfEven }", "HalfEven"),
        ("fn f(string s) → i32 { return s ↦ i32 via Hex ⊥ 0 }", "Hex"),
        ("fn f(string s) → u8 { return s ↦ u8 via Bin ⊥ 0 }", "Bin"),
        ("fn f(string s) → i32 { return s ↦ i32 via Oct ⊥ 0 }", "Oct"),
        ("main { let _ v ← |de ad be ef|[0‥4] ↦ u32 via Be }", "Be"),
        ("main { let _ v ← |de ad be ef|[0‥4] ↦ u32 via Le }", "Le"),
        ("fn f(char c) → u32 { return c ↦ u32 via Code }", "Code"),
    ] {
        let diagnostics = diagnostics_with(english_config(), source);
        assert_eq!(
            diagnostics.len(),
            1,
            "{source}: expected exactly one diagnostic, got {diagnostics:?}"
        );
        let diagnostic = &diagnostics[0];
        assert!(diagnostic.is_error(), "{source}: {diagnostic:?}");
        assert_eq!(
            diagnostic.diagnostic_id,
            Some(DiagnosticId::ConversionViaUnknownHint),
            "{source}: {diagnostic:?}"
        );
        let hint_arg = diagnostic
            .args
            .iter()
            .find(|arg| arg.name == "hint")
            .map(|arg| arg.value.as_str());
        assert_eq!(hint_arg, Some(hint), "{source}: {diagnostic:?}");
    }
}

#[test]
fn retired_interval_conversion_targets_reject_via_hints() {
    for source in [
        "functio f(numerus n) → numerus { redde n ↦ 0‥10 via hex }",
        "functio f(numerus n) → numerus { redde n ↦ 0‥=10 via hex }",
    ] {
        let diagnostics = diagnostics_with(latin_config(), source);
        assert!(
            diagnostics
                .iter()
                .any(|diagnostic| diagnostic.is_error()
                    && diagnostic.diagnostic_id == Some(DiagnosticId::ExpectedTypeName)),
            "diagnostics for {source:?}: {diagnostics:?}"
        );
    }
}

#[test]
fn via_on_a_target_that_takes_no_hint_is_a_structured_error() {
    // A numeric range is not a conversion target: `↦ 0‥10` is retired as a
    // clamp spelling, so the type slot only holds named targets here.
    for source in [
        "functio f(numerus n) → textus { redde n ↦ textus via hex }",
        "functio f(numerus n) → bivalens { redde n ↦ bivalens via le }",
        "functio f(numerus n) → lista<numerus> { redde n ↦ lista<numerus> via hex }",
        "functio f(verba[4] n) → lista<b32, magnitudo 4> { redde n ↦ lista<b32, magnitudo 4> via le }",
    ] {
        assert_id(
            &diagnostics_with(latin_config(), source),
            DiagnosticId::ConversionViaTargetTakesNoHint,
        );
    }
}

#[test]
fn a_register_target_takes_a_via_hint() {
    // The register windows carry `be`/`le` in the clause like any other target.
    for source in [
        "functio w(lista<b8> c) → vector<u32, magnitudo 4> { redde c[0‥16] ↦ vector<u32, magnitudo 4> via be }",
        "functio o(vector<u32, magnitudo 4> v) → lista<b8, magnitudo 16> { redde v ↦ lista<b8, magnitudo 16> via le }",
    ] {
        let diagnostics = diagnostics_with(latin_config(), source);
        assert!(
            !diagnostics.iter().any(crate::Diagnostic::is_error),
            "{source}: {diagnostics:?}"
        );
    }
}

#[test]
fn bounded_complex_list_targets_take_endian_hints() {
    for source in [
        "functio f(lista<b8> c) → lista<complexus<f32>, magnitudo 2> { redde c ↦ lista<complexus<f32>, magnitudo 2> via be }",
        "functio f(lista<b8> c) → lista<complexus<f32>, magnitudo 2‥4> { redde c ↦ lista<complexus<f32>, magnitudo 2‥4> via le }",
    ] {
        let diagnostics = diagnostics_with(latin_config(), source);
        assert!(
            !diagnostics.iter().any(crate::Diagnostic::is_error),
            "{source}: {diagnostics:?}"
        );
    }
}

#[test]
fn the_retired_register_tail_is_rejected_pointing_at_the_clause() {
    for source in [
        "functio w(lista<b8> c) → vector<u32, magnitudo 4> { redde c[0‥16] ↦ vector<u32, magnitudo 4><be> }",
        "functio o(vector<u32, magnitudo 4> v) → lista<b8, magnitudo 16> { redde v ↦ lista<b8, magnitudo 16><le> }",
    ] {
        assert_id(
            &diagnostics_with(latin_config(), source),
            DiagnosticId::ConversionHintTailArgument,
        );
    }
}

#[test]
fn via_without_a_hint_is_a_parse_error_issue() {
    assert_id(
        &diagnostics_with(latin_config(), "functio f(textus s) → i32 { redde s ↦ i32 via }"),
        DiagnosticId::ConversionViaMissingHint,
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn via_stays_an_ordinary_name_in_a_program_that_also_uses_the_clause() {
    let code = rust_code(
        latin_config(),
        r"functio f(textus via) → i32 {
    sit _ n ← via ↦ i32 via hex ⊥ 0
    redde n
}",
    );
    assert!(code.contains("via"), "{code}");
}

#[test]
fn every_installed_pack_spells_the_clause_word() {
    // The clause word is a keyword row in each installed pack. The six
    // translated packs carry unreviewed proposals (pack-owner work); the row
    // itself is gated by the pack-completeness tests.
    for (id, word) in [
        ("en", "via"),
        ("la", "via"),
        ("ar", "عبر"),
        ("hi", "द्वारा"),
        ("th-TH", "ผ่านทาง"),
        ("vi", "thông_qua"),
        ("zh-Hans", "经由"),
        ("zh-Hant", "經由"),
    ] {
        let pack = pack(id);
        let spelling = radix_lexer::KeywordPack::keyword_spelling(&pack, "via")
            .unwrap_or_else(|| panic!("{id} pack has no `via` keyword row"));
        assert_eq!(spelling, word, "{id} clause word");
    }
}

fn vietnamese_config() -> Config {
    Config::new().with_locale_pack(pack("vi"))
}

#[test]
fn vietnamese_floor_policy_checks_and_lowers_like_english() {
    let en_src = "fn f(f64 x) → i64 { return x ↦ i64 via floor ⊥ 0 }";
    let vi_src = "hàm f(f64 x) → i64 { trả x ↦ i64 thông_qua làm_tròn_xuống ⊥ 0 }";

    assert!(
        !diagnostics_with(english_config(), en_src)
            .iter()
            .any(crate::Diagnostic::is_error),
        "en via floor should check cleanly"
    );
    assert!(
        !diagnostics_with(vietnamese_config(), vi_src)
            .iter()
            .any(crate::Diagnostic::is_error),
        "vi thông_qua làm_tròn_xuống should check cleanly"
    );

    #[cfg(feature = "hir-rust")]
    {
        let en_rust = rust_code(english_config().with_target(Target::HirRust), en_src);
        let vi_rust = rust_code(vietnamese_config().with_target(Target::HirRust), vi_src);
        assert_eq!(
            vi_rust, en_rust,
            "vi `thông_qua làm_tròn_xuống` must emit identical Rust to en `via floor`"
        );
    }

    // Conversion-directed assignment (`↤`) also claims the localized policy.
    let vi_assign = "hàm g(f64 x) → i64 { đặt i64 a ↤ x thông_qua làm_tròn_xuống ⊥ 0\n trả a }";
    assert!(
        !diagnostics_with(vietnamese_config(), vi_assign)
            .iter()
            .any(crate::Diagnostic::is_error),
        "vi `↤` with `thông_qua làm_tròn_xuống` should check cleanly"
    );
}

#[test]
fn vietnamese_english_floor_spelling_is_rejected_as_unknown_hint() {
    let source = "hàm f(f64 x) → i64 { trả x ↦ i64 thông_qua floor ⊥ 0 }";
    let diagnostics = diagnostics_with(vietnamese_config(), source);
    let diagnostic = diagnostics
        .iter()
        .find(|d| d.is_error())
        .unwrap_or_else(|| panic!("expected error diagnostic, got: {diagnostics:?}"));
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(DiagnosticId::ConversionViaUnknownHint),
        "{diagnostic:?}"
    );
    let hint_arg = diagnostic
        .args
        .iter()
        .find(|arg| arg.name == "hint")
        .map(|arg| arg.value.as_str());
    assert_eq!(hint_arg, Some("floor"), "{diagnostic:?}");
}

#[test]
fn policy_words_stay_ordinary_identifiers_and_methods_under_en_and_vi() {
    let en_src = r#"fn hex() → int {
    return 2
}

fn check(f64 x) → int {
    let int code ← 1
    let int floored ← x.floor()
    let int rounded ← x ↦ int via floor ⊥ 0
    let i32 parsed ← "ff" ↦ i32 via hex ⊥ 0
    return code + hex() + floored + rounded + (parsed ↦ int)
}"#;
    let en_diags = diagnostics_with(english_config(), en_src);
    assert!(
        !en_diags.iter().any(crate::Diagnostic::is_error),
        "en identifiers/methods named like policy words must resolve: {en_diags:?}"
    );

    let vi_src = r#"hàm hex() → số {
    trả 2
}

hàm thập_lục_phân() → số {
    trả 3
}

hàm làm_tròn_xuống() → số {
    trả 5
}

hàm kiem_tra(f64 x) → số {
    đặt số code ← 1
    đặt số mã ← 4
    đặt số f ← x.floor()
    đặt số r ← x ↦ số thông_qua làm_tròn_xuống ⊥ 0
    đặt i32 p ← "ff" ↦ i32 thông_qua thập_lục_phân ⊥ 0
    trả code + mã + hex() + thập_lục_phân() + làm_tròn_xuống() + f + r + (p ↦ số)
}"#;
    let vi_diags = diagnostics_with(vietnamese_config(), vi_src);
    assert!(
        !vi_diags.iter().any(crate::Diagnostic::is_error),
        "vi identifiers/methods named like policy words must resolve: {vi_diags:?}"
    );
}

#[test]
fn via_hint_exemplar_round_trips_en_la_vi_en() {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference/conversio/via/via-hint.fab");
    let raw = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
    // Extract the `+++ faber` source section (strip corpus TOML/stdout sections).
    let faber_marker = "+++ faber\n";
    let body_start = raw
        .find(faber_marker)
        .expect("via-hint.fab has +++ faber section")
        + faber_marker.len();
    let rest = &raw[body_start..];
    let body_end = rest.find("\n+++ ").unwrap_or(rest.len());
    let en_body = &rest[..body_end];

    let en_pack = pack("en");
    let la_pack = pack("la");
    let vi_pack = pack("vi");
    let en_session = crate::driver::Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_locale_pack(en_pack.clone()),
    );
    let la_session = crate::driver::Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_locale_pack(la_pack.clone()),
    );
    let vi_session = crate::driver::Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_locale_pack(vi_pack.clone()),
    );

    let en_baseline = crate::driver::reemit_faber(&en_session, &en_pack, "via-hint.fab", en_body);
    assert!(en_baseline.success(), "en format failed: {:?}", en_baseline.diagnostics);
    let en_baseline_code = en_baseline.output.expect("en baseline output").code;

    let to_la = crate::driver::reemit_faber(&en_session, &la_pack, "via-hint.fab", en_body);
    assert!(to_la.success(), "en → la failed: {:?}", to_la.diagnostics);
    let la_code = to_la.output.expect("la output").code;
    assert!(la_code.contains("via hex"), "la should keep `via hex`:\n{la_code}");
    assert!(la_code.contains("via code"), "la should keep `via code`:\n{la_code}");

    let to_vi = crate::driver::reemit_faber(&la_session, &vi_pack, "via-hint-la.fab", &la_code);
    assert!(to_vi.success(), "la → vi failed: {:?}", to_vi.diagnostics);
    let vi_code = to_vi.output.expect("vi output").code;
    assert!(
        vi_code.contains("thông_qua thập_lục_phân"),
        "vi should localize `via hex`:\n{vi_code}"
    );
    assert!(vi_code.contains("thông_qua mã"), "vi should localize `via code`:\n{vi_code}");

    let back_en = crate::driver::reemit_faber(&vi_session, &en_pack, "via-hint-vi.fab", &vi_code);
    assert!(back_en.success(), "vi → en failed: {:?}", back_en.diagnostics);
    let back_en_code = back_en.output.expect("en roundtrip output").code;
    assert_eq!(
        back_en_code, en_baseline_code,
        "en → la → vi → en round-trip of via-hint.fab must preserve canonical en output"
    );
}
