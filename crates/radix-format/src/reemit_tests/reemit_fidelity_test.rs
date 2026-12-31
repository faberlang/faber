//! Re-emission fidelity round-trips driven from source text.
//!
//! Each test compiles a source document through the full canonical path
//! (parse → lower → analyze → emit, presentation attached) and locks two
//! contracts: the emitted spelling for the construct under test, and
//! idempotence (re-emitting the emitted source is byte-identical).

use crate::diagnostics::DiagnosticId;
use crate::driver::{AnalyzeRequest, Config, ModuleImportContract, Session, analyze_source};
use crate::program::compile::prepare_program_module_for_name;
use crate::reemit_faber;
use crate::semantic::passes::visibility_annotation::VisibilityTier;
use radix_module::Target;
use radix_module::file_interface::{
    FileExport, FileExportKind, FileInterface, InterfaceEnumVariant, InterfaceNominalExport,
};
use radix_module::test_support::library_home_test_support;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

fn latin_source_session() -> Session {
    Session::new(Config::default().with_latin_locale().with_dev_locale_root())
}

fn emit_once(source: &str) -> String {
    let session = latin_source_session();
    let emit_pack = crate::locale::latin_locale_pack();
    let result = reemit_faber(&session, &emit_pack, "fidelity.fab", source);
    assert!(
        result.success(),
        "compile failed: {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    result.output.expect("emit should produce output").code
}

/// emit(emit(source)) == emit(source): the canonical output is a fixed point.
fn assert_idempotent(source: &str) -> String {
    let first = emit_once(source);
    let second = emit_once(&first);
    assert_eq!(first, second, "re-emission must be idempotent");
    first
}

#[test]
fn reduction_surface_round_trips_in_latin_english_and_simplified_chinese() {
    let cases = [
        (
            "la",
            "reducta via summa ex",
            "functio total(tf32[4] xs) → f32 { redde reducta via summa ex xs }\n",
            "functio total(tf32[4] xs) → f32 { redde reducta via unknown ex xs }\n",
            "functio total(tf32[4] xs) → f32 { redde reducta ex xs }\n",
            "summa, factum, maxima, minima, argmaxima, argminima, omnia, quilibet, numeratio, prima",
        ),
        (
            "en",
            "reduce via sum from",
            "fn total(tf32[4] xs) → f32 { return reduce via sum from xs }\n",
            "fn total(tf32[4] xs) → f32 { return reduce via unknown from xs }\n",
            "fn total(tf32[4] xs) → f32 { return reduce from xs }\n",
            "sum, product, max, min, argmax, argmin, all, any, count, first",
        ),
        (
            "zh-Hans",
            "归约 经由 求和 取自",
            "函数 total(tf32[4] xs) → f32 { 返回 归约 经由 求和 取自 xs }\n",
            "函数 total(tf32[4] xs) → f32 { 返回 归约 经由 unknown 取自 xs }\n",
            "函数 total(tf32[4] xs) → f32 { 返回 归约 取自 xs }\n",
            "求和, 求积, 最大, 最小, 最大值索引, 最小值索引, 全部, 任一, 计数, 第一个",
        ),
    ];
    for (locale, surface, source, invalid_source, missing_via_source, operators) in cases {
        let pack = crate::locale::LocalePack::from_toml_path(
            crate::locale::workspace_locale_pack_path(locale),
        )
        .unwrap_or_else(|error| panic!("{locale} pack loads: {error:?}"));
        let session = Session::new(
            Config::default()
                .with_latin_locale()
                .with_resolved_locale_pack(pack.clone()),
        );
        let emit = |input: &str| {
            let result = reemit_faber(&session, &pack, "reducta.fab", input);
            assert!(
                result.success(),
                "{locale}: {:?}",
                result
                    .diagnostics
                    .iter()
                    .map(|diagnostic| (diagnostic.diagnostic_id, diagnostic.args.clone()))
                    .collect::<Vec<_>>()
            );
            result.output.expect("re-emitted program").code
        };
        let first = emit(source);
        assert!(first.contains(surface), "{locale}: {first}");
        assert_eq!(
            emit(&first),
            first,
            "{locale} reduction output is not idempotent"
        );

        for (invalid, expected_id, expected_word) in [
            (
                invalid_source,
                DiagnosticId::ReductionUnknownOperator,
                Some("unknown"),
            ),
            (missing_via_source, DiagnosticId::ReductionRequiresVia, None),
        ] {
            let diagnostics = match analyze_source(
                &session,
                "reducta-invalid.fab",
                invalid,
                AnalyzeRequest::default(),
            ) {
                Ok(unit) => unit.diagnostics,
                Err(diagnostics) => diagnostics,
            };
            let diagnostic = diagnostics
                .iter()
                .find(|diagnostic| diagnostic.diagnostic_id == Some(expected_id))
                .unwrap_or_else(|| {
                    panic!("{locale}: missing {expected_id:?} diagnostic: {diagnostics:?}")
                });
            assert_eq!(
                diagnostic
                    .args
                    .iter()
                    .find(|arg| arg.name == "operators")
                    .map(|arg| arg.value.as_str()),
                Some(operators),
                "{locale} {expected_id:?} operator list"
            );
            if let Some(word) = expected_word {
                assert_eq!(
                    diagnostic
                        .args
                        .iter()
                        .find(|arg| arg.name == "word")
                        .map(|arg| arg.value.as_str()),
                    Some(word),
                    "{locale} {expected_id:?} authored word"
                );
            }
        }
    }
}

#[test]
fn parameterized_via_slots_round_trip_verbatim() {
    let source = concat!(
        "+++\nlocale = \"en\"\n+++\n",
        "@ public\n",
        "fn fold<via V>(tf32[4] xs) → f32 {\n",
        "    return reduce via V from xs\n",
        "}\n\n",
        "@ public\n",
        "kernel prefix<via V>(tf32[4] xs) → tf32[4] {\n",
        "    return scan via V from xs at [i] thread lane let value {\n",
        "        return value\n",
        "    }\n",
        "}\n\n",
        "@ public\n",
        "fn forward_prefix<via W>(tf32[4] xs) → tf32[4] {\n",
        "    return prefix<via W>(xs)\n",
        "}\n\n",
        "@ public\n",
        "fn ordered<via V>(list<signed> xs) → list<signed> {\n",
        "    return sort via V from xs\n",
        "}\n\n",
        "@ public\n",
        "fn cast_value<via V>(f64 x) → i32 {\n",
        "    return x ↦ i32 via V ⊥ 0\n",
        "}\n\n",
        "@ public\n",
        "fn cast_assign<via V>(f64 x) → i32 {\n",
        "    mut i32 out ← 0\n",
        "    out ↤ x via V ⊥ 0\n",
        "    return out\n",
        "}\n",
    );
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("en pack loads");
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_resolved_locale_pack(pack.clone()),
    );
    let emit = |input: &str| {
        let result = reemit_faber(&session, &pack, "via-policy.fab", input);
        assert!(
            result.success(),
            "compile failed: {:?}",
            result
                .diagnostics
                .iter()
                .map(|diagnostic| (diagnostic.diagnostic_id, diagnostic.args.clone()))
                .collect::<Vec<_>>()
        );
        result.output.expect("re-emitted program").code
    };
    let first = emit(source);
    assert!(first.contains("reduce via V from xs"), "{first}");
    assert!(first.contains("scan via V from xs"), "{first}");
    assert!(first.contains("sort via V from xs"), "{first}");
    assert!(first.contains("x ↦ i32 via V ⊥ 0"), "{first}");
    assert!(first.contains("out ↤ x via V ⊥ 0"), "{first}");
    assert_eq!(
        emit(&first),
        first,
        "parameterized via output is not idempotent"
    );
}

#[test]
fn scan_surface_round_trips_with_total_order_and_thread_body() {
    let source = "+++\nlocale = \"la\"\n+++\n@ nucleum\nfunctio prefix(tensor<f32, [4]> xs) → tensor<f32, [4]> {\n    redde scan via summa total exclusive ex xs apud [i] order descendens filum lane sit value { redde value }\n}\n";
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_dev_locale_root()
            .with_latin_locale(),
    );
    let pack = crate::locale::latin_locale_pack();
    let emit = |input: &str| {
        let result = reemit_faber(&session, &pack, "scan.fab", input);
        assert!(
            result.success(),
            "compile failed: {:?}",
            result
                .diagnostics
                .iter()
                .map(|diagnostic| diagnostic.diagnostic_id)
                .collect::<Vec<_>>()
        );
        result.output.expect("emit should produce output").code
    };
    let emitted = emit(source);
    assert_eq!(emit(&emitted), emitted, "scan output is not idempotent");
    assert!(
        emitted.contains(
            "scan via summa total exclusive ex xs apud [i] order descendens filum lane sit value"
        ),
        "canonical scan form missing from output: {emitted}"
    );
}

/// `sit x ↦ <target> <body>` reduction binder conversions survive the full
/// driver path in both locales: the artifact-boundary witness producer gates
/// the tail, the emitted source keeps the authored conversion (plain block,
/// compact `∴`, and filter forms), the synthesized `__reducta_raw_` binder
/// never surfaces, and re-emission is a fixed point.
#[test]
fn reduction_binder_conversion_tail_round_trips_through_production_witnesses() {
    for (locale_name, fun, ret, from, let_, if_) in [
        ("la", "functio", "redde", "ex", "sit", "si"),
        ("en", "fn", "return", "from", "let", "if"),
    ] {
        let pack = crate::locale::LocalePack::from_toml_path(
            crate::locale::workspace_locale_pack_path(locale_name),
        )
        .unwrap_or_else(|error| panic!("{locale_name} pack loads: {error:?}"));
        let session = crate::driver::Session::new(
            crate::driver::Config::default()
                .with_latin_locale()
                .with_resolved_locale_pack(pack.clone()),
        );
        for tail in [
            format!("{{ {let_} f32 y ← x\n        {ret} y\n    }}"),
            "∴ x".to_string(),
            format!("{if_} x ≻ 0 ∴ x"),
        ] {
            let source = format!(
                "{fun} total(tensor<f32, [4]> xs) → f32 {{ {ret} ∑ {from} xs {let_} x ↦ f32 {tail} }}\n"
            );
            let emit = |input: &str| {
                let result = reemit_faber(&session, &pack, "reducta-tail.fab", input);
                assert!(
                    result.success(),
                    "{locale_name}: {:?}",
                    result
                        .diagnostics
                        .iter()
                        .map(|diagnostic| diagnostic.diagnostic_id)
                        .collect::<Vec<_>>()
                );
                result.output.expect("re-emitted program").code
            };
            let first = emit(&source);
            assert!(
                first.contains(&format!("{let_} x ↦ f32")),
                "{locale_name}: {first}"
            );
            assert!(!first.contains("__reducta_raw_"), "{locale_name}: {first}");
            assert_eq!(
                emit(&first),
                first,
                "{locale_name} tail output is not idempotent"
            );
        }
    }
}

/// Lockstep `sit x [↦ T] cum y [↦ U]` binder conversions survive the full
/// production driver path in both locales, preserving per-binder tails,
/// fallbacks, and filters idempotently without leaking synthetic raw binders.
#[test]
fn lockstep_reduction_binder_conversion_tails_round_trip_through_production_witnesses() {
    for (locale_name, fun, ret, from, with, let_, if_, int) in [
        (
            "la", "functio", "redde", "ex", "cum", "sit", "si", "numerus",
        ),
        ("en", "fn", "return", "from", "with", "let", "if", "int"),
    ] {
        let pack = crate::locale::LocalePack::from_toml_path(
            crate::locale::workspace_locale_pack_path(locale_name),
        )
        .unwrap_or_else(|error| panic!("{locale_name} pack loads: {error:?}"));
        let session = crate::driver::Session::new(
            crate::driver::Config::default()
                .with_latin_locale()
                .with_resolved_locale_pack(pack.clone()),
        );
        let cases = [
            (
                format!(
                    "{fun} mix(tensor<i8, [4]> a, tensor<i8, [4]> b) → {int} {{ {ret} ∑ {from} a {with} b {let_} j ↦ {int} {with} k ↦ u8 ⊥ 7 {if_} k ≻ 2 ∴ j + k }}\n"
                ),
                format!("{let_} j ↦ {int} {with} k ↦ u8 ⊥ 7"),
            ),
            (
                format!(
                    "{fun} mix(tensor<i8, [4]> a, tensor<i8, [4]> b) → {int} {{ {ret} ∑ {from} a {with} b {let_} j {with} k ↦ {int} ⊥ 7 {if_} k ≻ 2 ∴ (j ↦ {int}) + k }}\n"
                ),
                format!("{let_} j {with} k ↦ {int} ⊥ 7"),
            ),
        ];
        for (source, expected) in cases {
            let emit = |input: &str| {
                let result = reemit_faber(&session, &pack, "reducta-lockstep-tail.fab", input);
                assert!(
                    result.success(),
                    "{locale_name}: {:?}",
                    result
                        .diagnostics
                        .iter()
                        .map(|diagnostic| diagnostic.diagnostic_id)
                        .collect::<Vec<_>>()
                );
                result.output.expect("re-emitted program").code
            };
            let first = emit(&source);
            assert!(first.contains(&expected), "{locale_name}: {first}");
            assert!(!first.contains("__reducta_raw_"), "{locale_name}: {first}");
            assert_eq!(
                emit(&first),
                first,
                "{locale_name} lockstep tail output is not idempotent"
            );
        }
    }
}

/// `ordinata via Dir (ex | de) source [body]` re-emits at the source locale,
/// the loop binder stays the loop's, the words stay plain identifiers
/// elsewhere, and every target types the node.
#[test]
fn sort_expression_round_trips_in_latin_and_english_and_typechecks() {
    let cases = [
        (
            "la",
            "functio f(lista<signatus> xs, tabula<textus, numerus> m) → vacuum {\n    sit lista<signatus> a ← ordinata via ascendens ex xs\n    sit lista<textus> k ← ordinata via descendens de m\n    sit lista<signatus> b ← ordinata via ascendens ex xs sit p {\n        redde p\n    }\n    sit lista<textus> s ← ordinata via ascendens de m\n    itera ex s sit n {\n        scribe n\n    }\n    varia signatus ordinata ← 1\n    varia signatus ascendens ← 2\n    varia lista<signatus> ys ← [3, 1]\n    ys.ordina()\n}\n",
            [
                "ordinata via ascendens ex xs",
                "ordinata via descendens de m",
                "ordinata via ascendens ex xs sit p {",
            ],
        ),
        (
            "en",
            "fn f(list<signed> xs, map<string, int> m) → none {\n    let list<signed> a ← sort via asc from xs\n    let list<string> k ← sort via desc ref m\n    let list<signed> b ← sort via asc from xs let p {\n        return p\n    }\n    let list<string> s ← sort via asc ref m\n    for from s let n {\n        print n\n    }\n    mut signed sort ← 1\n    mut signed asc ← 2\n    mut list<signed> ys ← [3, 1]\n    ys.sort()\n}\n",
            [
                "sort via asc from xs",
                "sort via desc ref m",
                "sort via asc from xs let p {",
            ],
        ),
    ];
    for (locale, source, surfaces) in cases {
        let source = if locale == "la" {
            format!("+++\nlocale = \"la\"\n+++\n{source}")
        } else {
            source.to_owned()
        };
        let pack = crate::locale::LocalePack::from_toml_path(
            crate::locale::workspace_locale_pack_path(locale),
        )
        .unwrap_or_else(|error| panic!("{locale} pack loads: {error:?}"));
        let session = Session::new(
            Config::default()
                .with_latin_locale()
                .with_resolved_locale_pack(pack.clone()),
        );
        let emit = |input: &str| {
            let result = reemit_faber(&session, &pack, "sort.fab", input);
            assert!(
                result.success(),
                "{locale}: {:?}",
                result
                    .diagnostics
                    .iter()
                    .map(|diagnostic| diagnostic.diagnostic_id)
                    .collect::<Vec<_>>()
            );
            result.output.expect("re-emitted program").code
        };
        let first = emit(&source);
        for surface in surfaces {
            assert!(
                first.contains(surface),
                "{locale}: missing `{surface}` in\n{first}"
            );
        }
        assert_eq!(
            emit(&first),
            first,
            "{locale} sort output is not idempotent"
        );

        // Typecheck types the node on every target: no sort issue is raised.
        let mut check_session = Session::new(
            Config::default()
                .with_latin_locale()
                .with_resolved_locale_pack(pack.clone()),
        );
        check_session.config.target = Target::HirRust;
        let diagnostics = match analyze_source(
            &check_session,
            "sort-check.fab",
            &first,
            AnalyzeRequest::default(),
        ) {
            Ok(unit) => unit.diagnostics,
            Err(diagnostics) => diagnostics,
        };
        assert!(
            !diagnostics.iter().any(|diagnostic| matches!(
                diagnostic.diagnostic_id,
                Some(
                    DiagnosticId::SortBodyRequiresReturn
                        | DiagnosticId::SortKeyUnordered
                        | DiagnosticId::SortRefRequiresMap
                        | DiagnosticId::SortSourceNotCollection
                        | DiagnosticId::SortSourceUnordered
                        | DiagnosticId::SortTensorUnsupported
                        | DiagnosticId::SortUnknownDirection
                        | DiagnosticId::SortExpressionUnsupported
                        | DiagnosticId::SortRequiresSource
                        | DiagnosticId::SortRequiresVia
                        | DiagnosticId::ParseSortUnknownDirection
                )
            )),
            "{locale}: unexpected sort diagnostic: {diagnostics:?}"
        );
    }
}

#[test]
fn trap_body_comments_survive_round_trip() {
    for source in [
        "functio f() { sit ∪ r ← capta {\n# trap body\n1\n} }\n",
        "functio f() { sit ∪ r ← capta {\n# preamble\nsit signatus x ← 1\n# trap body\n# second tail comment\nx\n# block end\n} }\n",
    ] {
        let first = emit_once(source);
        let second = emit_once(&first);
        for comment in source.lines().filter(|line| line.starts_with('#')) {
            assert!(
                first.contains(comment),
                "first format lost `{comment}`:\n{first}"
            );
            assert!(
                second.contains(comment),
                "second format lost `{comment}`:\n{second}"
            );
        }
        assert_eq!(first, second, "trap formatting must be idempotent");
    }
}

#[test]
fn access_marked_parameter_forms_keep_their_inner_type() {
    let source = "genus Box { varia signatus value }\nfunctio update(varia Box box, de lista<signatus> items, varia signatus count, de li32 compact) { tacet }\n";
    let emitted = assert_idempotent(source);
    assert!(emitted.contains("varia Box box"), "{emitted}");
    assert!(emitted.contains("de lista<signatus> items"), "{emitted}");
    assert!(emitted.contains("varia signatus count"), "{emitted}");
    assert!(emitted.contains("de li32 compact"), "{emitted}");
}

/// N7c/N7d: the bare width marker is the only numeric spelling (the parser
/// rejects the wrapped forms), in every type position including a `casu` type
/// pattern; bare `numerus` / `fractus` stay and the policy word keeps its own
/// spelling.
#[test]
fn bare_numeric_markers_re_emit_unchanged() {
    let source = "functio f(u8 a, f32 b, signatus n, exactus<u16> c, lista<i32> xs, u8 ∪ textus u) → f64 {\n    discerne u {\n        casu u8 sit v { tacet }\n        casu textus { tacet }\n    }\n    sit d64 d ← 1\n    redde b ↦ f64\n}\n";
    let emitted = assert_idempotent(source);
    for expected in [
        "f(u8 a, f32 b, signatus n, exactus<u16> c, lista<i32> xs,",
        "casu u8 sit v",
        "sit d64 d",
        "b ↦ f64",
    ] {
        assert!(
            emitted.contains(expected),
            "missing `{expected}` in:\n{emitted}"
        );
    }
}

fn imported_token_interface() -> FileInterface {
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "TokenKind".to_owned(),
        kind: FileExportKind::Enum(InterfaceNominalExport {
            params: Vec::new(),
            name: "TokenKind".to_owned(),
            methods: Vec::new(),
            shared_fields: Vec::new(),
            radix_contract: None,
            variants: vec![InterfaceEnumVariant {
                name: "Palabra".to_owned(),
                fields: Vec::new(),
            }],
        }),
    });
    interface
}

struct LibraryHomeGuard {
    previous: Option<PathBuf>,
}

impl LibraryHomeGuard {
    fn set(home: &Path) -> Self {
        let previous = library_home_test_support::set_thread_library_home(Some(home.to_path_buf()));
        Self { previous }
    }
}

impl Drop for LibraryHomeGuard {
    fn drop(&mut self) {
        library_home_test_support::set_thread_library_home(self.previous.take());
    }
}

fn emit_imported_variant_case(source: &str, locale: &str) -> String {
    let pack = if locale == "en" {
        let pack_path = crate::locale::workspace_locale_pack_path("en");
        crate::locale::LocalePack::from_toml_path(&pack_path).expect("installed en pack loads")
    } else {
        crate::locale::latin_locale_pack()
    };
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirFaber)
            .with_locale_pack(pack.clone()),
    );
    let contract = ModuleImportContract {
        namespace_exports: BTreeMap::from([(
            "token".to_owned(),
            BTreeMap::from([("TokenKind".to_owned(), VisibilityTier::Public)]),
        )]),
        file_interfaces: BTreeMap::from([("token".to_owned(), imported_token_interface())]),
        ..ModuleImportContract::default()
    };
    let analysis = analyze_source(
        &session,
        "alias-case.fab",
        source,
        AnalyzeRequest {
            cli_program: None,
            contract,
        },
    )
    .unwrap_or_else(|diagnostics| {
        panic!(
            "imported variant analysis failed: {:?}",
            diagnostics
                .iter()
                .map(|diag| diag.diagnostic_id)
                .collect::<Vec<_>>()
        )
    });
    let surface = crate::locale::KeywordSurface::new(&pack);
    let output =
        radix_module::codegen::generate_from_analyzed(Target::HirFaber, &analysis, &surface)
            .expect("imported variant emission");
    let radix_module::Output::Faber(output) = output else {
        panic!("expected Faber output");
    };
    output.code
}

#[test]
fn imported_alias_qualified_variant_path_round_trips_in_each_locale() {
    let latin = "importa ex \"./token\" token\n\nfunctio classify(token.TokenKind value) → textus {\n    elige value {\n        casu token.TokenKind.Palabra {\n            redde \"palabra\"\n        }\n        ceterum {\n            redde \"other\"\n        }\n    }\n}\n";
    let latin_first = emit_imported_variant_case(latin, "la");
    let latin_second = emit_imported_variant_case(&latin_first, "la");
    assert_eq!(
        latin_first, latin_second,
        "Latin re-emission must be idempotent"
    );
    assert!(
        latin_first.contains("casu token.TokenKind.Palabra"),
        "Latin alias-qualified variant path must survive:\n{latin_first}"
    );
    let latin_short = latin.replace("token.TokenKind.Palabra", "token.Palabra");
    let latin_short_output = emit_imported_variant_case(&latin_short, "la");
    assert!(
        latin_short_output.contains("casu token.Palabra"),
        "Latin two-part alias path must not be widened:\n{latin_short_output}"
    );

    let english = "import from \"./token\" token\n\nfn classify(token.TokenKind value) → string {\n    switch value {\n        case token.TokenKind.Palabra {\n            return \"palabra\"\n        }\n        default {\n            return \"other\"\n        }\n    }\n}\n";
    let english_first = emit_imported_variant_case(english, "en");
    let english_second = emit_imported_variant_case(&english_first, "en");
    assert_eq!(
        english_first, english_second,
        "English re-emission must be idempotent"
    );
    assert!(
        english_first.contains("case token.TokenKind.Palabra"),
        "English alias-qualified variant path must survive:\n{english_first}"
    );
    let english_short = english.replace("token.TokenKind.Palabra", "token.Palabra");
    let english_short_output = emit_imported_variant_case(&english_short, "en");
    assert!(
        english_short_output.contains("case token.Palabra"),
        "English two-part alias path must not be widened:\n{english_short_output}"
    );
}

#[test]
fn optional_call_with_variant_path_argument_round_trips() {
    // Keep the optional-call suffix from optional-call-order while exercising
    // an authored qualified variant path inside its argument list. The
    // canonical emit must leave that path resolvable on the re-analysis pass.
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("installed en pack loads");
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_resolved_locale_pack(pack.clone()),
    );
    let emit = |input: &str| {
        let result = reemit_faber(&session, &pack, "optional-variant-path.fab", input);
        assert!(
            result.success(),
            "optional call re-emission failed: {:?}",
            result
                .diagnostics
                .iter()
                .map(|diagnostic| diagnostic.diagnostic_id)
                .collect::<Vec<_>>()
        );
        result.output.expect("optional call output").code
    };
    let source = "enum Color { red, blue }\ntype Op = (Color) → Color\nfn identity(Color x) → Color { return x }\nmain {\n    mut Op ∪ none f ← identity\n    print f?(Color.red)\n}\n";
    let first = emit(source);
    assert!(
        first.contains("f?(Color.red)"),
        "variant path in optional call must survive:\n{first}"
    );
    assert_eq!(
        emit(&first),
        first,
        "optional call output must be idempotent"
    );
}

#[test]
fn canonical_revalidation_rejects_shortened_imported_variant_path() {
    let td = crate::test_support::test_temp_dir("canonical-revalidation-variant-path");
    let home = td.path().join("library-home");
    let provider_dir = home.join("canonicalrevalidation");
    let source_dir = provider_dir.join("src");
    fs::create_dir_all(&source_dir).expect("create provider source directory");
    fs::write(
        provider_dir.join("faber.toml"),
        r#"[package]
name = "canonicalrevalidation"
version = "0.1.0"
edition = "balbus"

[library]
provider = "canonicalrevalidation"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["clif"]

[locale]
locale = "la"
"#,
    )
    .expect("write provider manifest");
    let provider_path = source_dir.join("token.fab");
    let consumer_path = td.path().join("consumer.fab");
    fs::write(
        &provider_path,
        "@ publica\ndiscretio TokenKind {\n    Palabra\n}\n",
    )
    .expect("write imported variant provider");
    let source = "importa ex \"canonicalrevalidation:token\" token\n\nfunctio classify(token.TokenKind value) → textus {\n    elige value {\n        casu token.TokenKind.Palabra {\n            redde \"palabra\"\n        }\n        ceterum {\n            redde \"other\"\n        }\n    }\n}\n";
    fs::write(&consumer_path, source).expect("write imported variant consumer");

    let _library_home = LibraryHomeGuard::set(&home);
    let latin = crate::locale::latin_locale_pack();
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_locale_pack(latin.clone()),
    );
    let name = consumer_path.display().to_string();
    let prepared = prepare_program_module_for_name(&name, source, &session)
        .expect("prepare imported variant source");
    let analysis = analyze_source(
        &prepared.session,
        &name,
        source,
        AnalyzeRequest {
            cli_program: None,
            contract: prepared.contract,
        },
    )
    .expect("analyze imported variant source");
    let result = reemit_faber(
        &session,
        session
            .config
            .locale_pack
            .as_ref()
            .expect("emission locale pack"),
        &name,
        source,
    );
    assert!(
        result.success(),
        "faithful imported variant output must pass the gate: {:?}",
        result.diagnostics
    );
    let output = result.output.expect("faithful output").code;
    assert!(
        output.contains("token.TokenKind.Palabra"),
        "expected qualified output:\n{output}"
    );

    let shortened = output.replace("token.TokenKind.Palabra", "token.Palabra");
    let diagnostic =
        crate::compile::revalidate_emitted_output(&session, &name, &shortened, &analysis, &latin)
            .expect_err("shortened imported variant path must fail re-validation");
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(DiagnosticId::VariantPathSpellingMultisetDiverged)
    );
    assert_eq!(
        diagnostic
            .args
            .iter()
            .find(|arg| arg.name == "expected_count")
            .map(|arg| arg.value.as_str()),
        Some("1")
    );
    assert_eq!(
        diagnostic
            .args
            .iter()
            .find(|arg| arg.name == "actual_count")
            .map(|arg| arg.value.as_str()),
        Some("1")
    );
}

#[test]
fn canonical_revalidation_rejects_swapped_same_typed_sites() {
    let source = "functio swap() → signatus {\n    sit lista<exactus<u32>> first ← vacua\n    sit lista<u32> second ← vacua\n    redde 0\n}\n";
    let latin = crate::locale::latin_locale_pack();
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_locale_pack(latin.clone()),
    );
    let prepared = prepare_program_module_for_name("swapped-sites.fab", source, &session)
        .expect("prepare swapped-site source");
    let analysis = analyze_source(
        &prepared.session,
        "swapped-sites.fab",
        source,
        AnalyzeRequest {
            cli_program: None,
            contract: prepared.contract,
        },
    )
    .expect("analyze swapped-site source");
    let output = reemit_faber(
        &session,
        session
            .config
            .locale_pack
            .as_ref()
            .expect("emission locale pack"),
        "swapped-sites.fab",
        source,
    );
    assert!(
        output.success(),
        "faithful source must pass: {:?}",
        output.diagnostics
    );
    let emitted = output.output.expect("faithful output").code;
    let swapped = emitted
        .replace("lista<exactus<u32>> first", "lista<u32> first")
        .replace("lista<u32> second", "lista<exactus<u32>> second");
    let diagnostic = crate::compile::revalidate_emitted_output(
        &session,
        "swapped-sites.fab",
        &swapped,
        &analysis,
        &latin,
    )
    .expect_err("swapping same-typed authored forms must fail the occurrence-aware gate");
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(DiagnosticId::AuthoredTypeFormMapDiverged),
        "unexpected diagnostic: {diagnostic:?}"
    );
}

#[test]
fn optional_union_over_function_alias_keeps_the_alias_spelling() {
    // This uses the neighboring optional-call-flatten exemplar's English
    // function-alias and local-binding syntax. Reconciliation may flatten the
    // alias witness to its function payload, but the authored `Op ∪ none`
    // stays named.
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("en pack should load");
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_resolved_locale_pack(pack.clone()),
    );
    let emit = |source: &str| {
        let result = reemit_faber(&session, &pack, "optional-alias.fab", source);
        assert!(
            result.success(),
            "optional function alias should re-emit: {:?}",
            result
                .diagnostics
                .iter()
                .map(|diagnostic| diagnostic.diagnostic_id)
                .collect::<Vec<_>>()
        );
        result.output.expect("successful output").code
    };
    let source = "type Op = (signed) → signed ∪ none\n\nfn maybe(signed x) → signed ∪ none {\n    return null\n}\n\nmain {\n    let Op ∪ none f ← maybe\n}\n";
    let first = emit(source);
    assert!(
        first.contains("let Op ∪ none f"),
        "optional function alias must retain its authored spelling:\n{first}"
    );
    assert_eq!(
        emit(&first),
        first,
        "optional alias output must be idempotent"
    );
}

/// The corpus roundtrip leg's own contract on the four union and optional-chain
/// repro corpus files: one re-emission must succeed (which includes the emitted
/// text's re-validation) and a second re-emission must be byte-identical. The
/// corpus re-emit gate audits a single emission; stabilization is the leg's
/// extra claim, pinned here on the exact repro files so a regression fails a
/// unit test before it fails the corpus leg.
#[test]
fn corpus_roundtrip_leg_stabilizes_the_union_and_optional_chain_repros() {
    let repros = [
        "reference/operator-group/question-paren/optional-call-flatten.fab",
        "reference/operator-group/question-paren/optional-call-mut.fab",
        "reference/operator-group/question-paren/optional-call-order.fab",
        "reference/concept/reperta-over-optional-elements/find-optional-element.fab",
    ];
    let corpus = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus");
    // Mirror the roundtrip lane: a default session for the authored source, a
    // Latin-resolved session for the re-emitted text, one shared Latin emit pack.
    let first_session = Session::new(Config::default());
    let emit_pack = crate::locale::latin_locale_pack();
    let second_session =
        Session::new(Config::default().with_resolved_locale_pack(emit_pack.clone()));
    for repro in repros {
        let path = corpus.join(repro);
        let source =
            fs::read_to_string(&path).unwrap_or_else(|err| panic!("read corpus {repro}: {err}"));
        assert!(
            !source.trim().is_empty(),
            "corpus {repro} must not be empty"
        );
        let name = path.display().to_string();
        let first = reemit_faber(&first_session, &emit_pack, &name, &source);
        assert!(
            first.success(),
            "{repro} first Faber compile failed: {:?}",
            first.diagnostics
        );
        let first_code = first
            .output
            .expect("successful first emit carries output")
            .code;
        let second = reemit_faber(&second_session, &emit_pack, &name, &first_code);
        assert!(
            second.success(),
            "{repro} second Faber compile failed: {:?}",
            second
                .diagnostics
                .iter()
                .map(|diagnostic| diagnostic.diagnostic_id)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            second
                .output
                .expect("successful second emit carries output")
                .code,
            first_code,
            "{repro} must stabilize after one round-trip"
        );
    }
}

#[test]
fn field_walk_reemits_typed_body_and_authored_binders() {
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("installed en pack loads");
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_resolved_locale_pack(pack.clone()),
    );
    let source = "class Exhibit { let string title }\nmain {\n    let Exhibit p ← Exhibit { title = \"field walk\" }\n    mut list<string> rows ← empty\n    for from p at [field] let item {\n        rows.append(\"§=§\"(field, item))\n    }\n}\n";
    let emit = |input: &str| {
        let result = reemit_faber(&session, &pack, "field-walk.fab", input);
        assert!(
            result.success(),
            "field-walk re-emission failed: {:?}",
            result
                .diagnostics
                .iter()
                .map(|diagnostic| diagnostic.diagnostic_id)
                .collect::<Vec<_>>()
        );
        result.output.expect("field-walk output").code
    };
    let first = emit(source);
    assert!(
        first.contains("at [field] let item"),
        "binders must be preserved:\n{first}"
    );
    assert!(
        first.contains("rows.append("),
        "the en intrinsic spelling must be preserved:\n{first}"
    );
    assert!(
        !first.contains("def_"),
        "synthetic binder names must not leak:\n{first}"
    );
    assert_eq!(emit(&first), first, "field-walk output must be idempotent");

    let latin = crate::locale::latin_locale_pack();
    let latin_result = reemit_faber(&session, &latin, "field-walk.fab", source);
    assert!(
        latin_result.success(),
        "cross-locale field-walk re-emission failed: {:?}",
        latin_result
            .diagnostics
            .iter()
            .map(|diagnostic| diagnostic.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let latin_code = latin_result.output.expect("Latin field-walk output").code;
    assert!(
        latin_code.contains("rows.appende("),
        "Latin intrinsic spelling must be projected:\n{latin_code}"
    );
}

#[test]
fn field_walk_multi_arm_match_preserves_all_arms_and_intrinsic_projection() {
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("installed en pack loads");
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_resolved_locale_pack(pack.clone()),
    );
    let source = "class Exhibit {\n    let string ∪ signed title\n    let string ∪ signed rank\n}\nmain {\n    let Exhibit p ← Exhibit { title = \"field walk\", rank = 7 }\n    mut list<string> rows ← empty\n    for from p at [field] let item {\n        match item {\n            case string as s { rows.append(\"§=§\"(field, s)) }\n            case signed as n { rows.append(\"§=§\"(field, n)) }\n        }\n    }\n}\n";
    let en_result = reemit_faber(&session, &pack, "field-walk-match.fab", source);
    assert!(
        en_result.success(),
        "en field-walk match re-emission failed: {:?}",
        en_result
            .diagnostics
            .iter()
            .map(|diagnostic| diagnostic.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let en_code = en_result.output.expect("en output").code;
    assert!(
        en_code.contains("case string let s"),
        "missing string arm:\n{en_code}"
    );
    assert!(
        en_code.contains("case signed let n"),
        "missing signed arm:\n{en_code}"
    );
    assert_eq!(
        en_code.matches("rows.append(").count(),
        2,
        "missing append:\n{en_code}"
    );

    let latin = crate::locale::latin_locale_pack();
    let la_result = reemit_faber(&session, &latin, "field-walk-match.fab", source);
    assert!(
        la_result.success(),
        "la field-walk match re-emission failed: {:?}",
        la_result
            .diagnostics
            .iter()
            .map(|diagnostic| diagnostic.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let la_code = la_result.output.expect("la output").code;
    assert!(
        la_code.contains("casu textus sit s"),
        "missing textus arm:\n{la_code}"
    );
    assert!(
        la_code.contains("casu signatus sit n"),
        "missing signatus arm:\n{la_code}"
    );
    assert_eq!(
        la_code.matches("rows.appende(").count(),
        2,
        "missing appende:\n{la_code}"
    );
}

#[test]
fn nested_field_walk_preserves_canonical_intrinsics_across_locales() {
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("installed en pack loads");
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_resolved_locale_pack(pack.clone()),
    );
    let source = "class Inner {\n    let string ∪ signed leaf\n    let string ∪ signed count\n}\nclass Outer {\n    let Inner first\n    let Inner second\n}\nmain {\n    let Outer o ← Outer {\n        first = Inner { leaf = \"a\", count = 1 },\n        second = Inner { leaf = \"b\", count = 2 }\n    }\n    mut list<string> rows ← empty\n    for from o at [outer_field] let inner {\n        for from inner at [inner_field] let item {\n            match item {\n                case string as s { rows.append(\"§.§=§\"(outer_field, inner_field, s)) }\n                case signed as n { rows.append(\"§.§=§\"(outer_field, inner_field, n)) }\n            }\n        }\n    }\n}\n";
    let latin = crate::locale::latin_locale_pack();
    let la_result = reemit_faber(&session, &latin, "nested-field-walk.fab", source);
    assert!(
        la_result.success(),
        "la nested field-walk re-emission failed: {:?}",
        la_result
            .diagnostics
            .iter()
            .map(|diagnostic| diagnostic.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let la_code = la_result.output.expect("la nested output").code;
    assert!(
        la_code.contains("casu textus sit s"),
        "missing textus arm:\n{la_code}"
    );
    assert!(
        la_code.contains("casu signatus sit n"),
        "missing signatus arm:\n{la_code}"
    );
    assert_eq!(
        la_code.matches("rows.appende(").count(),
        2,
        "nested inner IteraCampi must project canonical `appende`:\n{la_code}"
    );
}

#[test]
fn zero_field_walk_reemits_authored_body() {
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("installed en pack loads");
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_resolved_locale_pack(pack.clone()),
    );
    let source = "class Empty { const signed COUNT = 0 }\nmain {\n    let Empty p ← Empty {}\n    for from p at [field] let item {\n        print \"unreachable\"\n    }\n}\n";
    let result = reemit_faber(&session, &pack, "empty-field-walk.fab", source);
    assert!(
        result.success(),
        "zero-field re-emission failed: {:?}",
        result
            .diagnostics
            .iter()
            .map(|diagnostic| diagnostic.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let code = result.output.expect("zero-field output").code;
    assert!(
        code.contains("print \"unreachable\""),
        "authored body must be retained:\n{code}"
    );
    assert!(
        code.contains("at [field] let item"),
        "authored binders must be retained:\n{code}"
    );
    assert!(
        !code.contains("def_"),
        "synthetic binder names must not leak:\n{code}"
    );
}

#[test]
fn canonical_revalidation_rejects_analysis_errors() {
    let latin = crate::locale::latin_locale_pack();
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_locale_pack(latin.clone()),
    );
    let source = "functio noop() → vacuum { }\n";
    let prepared = prepare_program_module_for_name("revalidation.fab", source, &session)
        .expect("prepare valid source");
    let analysis = analyze_source(
        &prepared.session,
        "revalidation.fab",
        source,
        AnalyzeRequest {
            cli_program: None,
            contract: prepared.contract,
        },
    )
    .expect("analyze valid source");
    let diagnostic = crate::compile::revalidate_emitted_output(
        &session,
        "revalidation.fab",
        "functio noop( → vacuum { }\n",
        &analysis,
        &latin,
    )
    .expect_err("invalid emitted source must fail re-validation");
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(DiagnosticId::VariantPathSpellingReanalysisFailed)
    );
    assert_eq!(
        diagnostic
            .args
            .iter()
            .find(|arg| arg.name == "expected_count")
            .map(|arg| arg.value.as_str()),
        Some("0")
    );
}

#[test]
fn cli_function_keeps_args_binding() {
    // GRAMMAR: `functio f() argumenta args` — the CLI bundle param rides the
    // postfix sugar slot, not the parameter list.
    // The bundle is only a binding here (no CLI program, so it is `ignotum`);
    // it is printed whole because `ignotum` has no fields to project.
    let code = assert_idempotent(
        "functio greet(textus nomen) argumenta args → vacuum {\n    scribe args\n}\n",
    );
    assert!(
        code.contains("functio greet(textus nomen) argumenta args → vacuum"),
        "argumenta binding must survive re-emission:\n{code}"
    );
}

#[test]
fn implicit_entry_reemits_top_level_statements() {
    // An implicit entry (no `incipit`) must not gain an explicit wrapper:
    // wrapped statements change the document form and can outlaw
    // top-level-only statements.
    //
    // design note retired top-level `fixum`/`varia` entirely (SEM062), including
    // under an implicit entry: `lower_program` still lowers any top-level
    // `fixum`/`varia` statement to a module item, not an implicit-entry
    // local. The fixture below uses only executable statements, which is
    // what this test actually exercises (the absence of an `incipit`
    // wrapper), not a declaration.
    let code = assert_idempotent("scribe 40 + 2\nscribe 41 + 1\n");
    assert!(
        !code.contains("incipit"),
        "implicit entry must stay implicit:\n{code}"
    );
}

#[test]
fn explicit_entry_keeps_main_wrapper() {
    let code = assert_idempotent("incipit {\n    scribe \"salve\"\n}\n");
    assert!(
        code.contains("incipit {"),
        "explicit entry must keep its wrapper:\n{code}"
    );
}

#[test]
fn negated_type_check_uses_infix_non_is() {
    // `<expr> non est <ty>`; a prefix `non` re-parses as `(non expr) est ty`.
    let code =
        assert_idempotent("functio probe(signatus x) → bivalens {\n    redde x ⊭ textus\n}\n");
    assert!(
        code.contains("x ⊭ textus"),
        "negated type check must keep the infix spelling:\n{code}"
    );
}

#[test]
fn conversion_via_clause_round_trips() {
    // design note: a convert hint is a `via` clause after the target, never a type
    // argument, and the canonical emitter keeps it there.
    //
    // design note retired top-level `fixum`; this binding moves inside `incipit`
    // (the clause spelling under test is unrelated to item vs. local scope).
    let code =
        assert_idempotent("incipit {\n    sit u32 le ← |de ad be ef|[0‥4] ↦ u32 via be\n}\n");
    assert!(
        code.contains("↦ u32 via be"),
        "conversio hint must re-emit as a via clause:\n{code}"
    );
}

#[test]
fn char_code_via_clause_round_trips() {
    // design note `n ↦ textus[1] via code`: the target stays the bounded scalar head.
    let code = assert_idempotent(
        "incipit {\n    sit textus[1] c ← 65 ↦ textus[1] via code ⊥ \"?\"\n    scribe c\n}\n",
    );
    assert!(
        code.contains("↦ textus[1] via code ⊥ \"?\""),
        "the code hint must re-emit as a via clause on the textus[1] head:\n{code}"
    );
}

#[test]
fn register_target_via_clause_round_trips() {
    // A register target keeps its hint in the clause, not as a bracketed tail.
    let code = assert_idempotent(
        "functio out(vector<u32, magnitudo 4> v) → lista<b8, magnitudo 16> {\n    redde v ↦ lista<b8, magnitudo 16> via le\n}\n",
    );
    assert!(
        code.contains("↦ lista<b8, [16]> via le"),
        "register hint must re-emit as a via clause:\n{code}"
    );
}

#[test]
fn empty_at_a_dense_slot_reemits_as_empty_in_each_locale() {
    // The checker rewrites `empty` at a dense slot into the typed zero; the
    // formatter prints what the author wrote, at the source's own locale, not
    // the `Type {}` it became.
    let cases = [
        (
            "la",
            "functio f() → vacuum {\n    varia tf32[2, 3] blank ← vacua\n}\n",
            "blank ← vacua",
            "{}",
        ),
        (
            "en",
            "fn f() → void {\n    mut tf32[2, 3] blank ← empty\n}\n",
            "blank ← empty",
            "{}",
        ),
        (
            "en",
            "fn f() → void {\n    mut vf32[4] lanes ← empty\n    mut mf32[2, 2] grid ← empty\n}\n",
            "grid ← empty",
            "{}",
        ),
    ];
    for (locale, source, expected, forbidden) in cases {
        let pack = crate::locale::LocalePack::from_toml_path(
            crate::locale::workspace_locale_pack_path(locale),
        )
        .unwrap_or_else(|error| panic!("{locale} pack loads: {error:?}"));
        let session = Session::new(
            Config::default()
                .with_latin_locale()
                .with_resolved_locale_pack(pack.clone()),
        );
        let emit = |input: &str| {
            let result = reemit_faber(&session, &pack, "empty_dense.fab", input);
            assert!(
                result.success(),
                "{locale}: {:?}",
                result
                    .diagnostics
                    .iter()
                    .map(|diag| diag.diagnostic_id)
                    .collect::<Vec<_>>()
            );
            result.output.expect("emit should produce output").code
        };
        let first = emit(source);
        assert!(
            first.contains(expected),
            "{locale}: `empty` must survive:\n{first}"
        );
        assert!(
            !first.contains(forbidden),
            "{locale}: no typed-zero braces:\n{first}"
        );
        assert_eq!(
            first,
            emit(&first),
            "{locale}: re-emission must be idempotent"
        );
    }
}

#[test]
fn axis_sugar_reemits_as_authored() {
    // Typecheck expands `t.sum(axis n)` / `t.mean(axis n)` and arg-extrema into the grouped
    // `__axis` reduction; the formatter must print the authored call and stay
    // a fixed point.
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap_or_else(|error| panic!("en pack loads: {error:?}"));
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_resolved_locale_pack(pack.clone()),
    );
    let emit = |input: &str| {
        let result = reemit_faber(&session, &pack, "axis_sugar.fab", input);
        assert!(
            result.success(),
            "{:?}",
            result
                .diagnostics
                .iter()
                .map(|diag| diag.diagnostic_id)
                .collect::<Vec<_>>()
        );
        result.output.expect("emit should produce output").code
    };
    let source = "fn f(tf32[2, 3] g) → void {\n    let tf32[3] d ← g.sum(axis 0)\n    let tf32[2] m ← g.mean(axis 1)\n    let tf32[2] hi ← g.max(axis 1)\n    let tf32[2] lo ← g.min(axis 1)\n    let tensor<signed ∪ none, [2]> winner ← g.argmax(axis 1)\n    let tensor<signed ∪ none, [2]> loser ← g.argmin(axis 1)\n}\n";
    let first = emit(source);
    assert!(
        first.contains("g.sum(axis 0)"),
        "authored sum axis must survive:\n{first}"
    );
    assert!(
        first.contains("g.mean(axis 1)"),
        "authored mean axis must survive:\n{first}"
    );
    assert!(
        first.contains("g.max(axis 1)"),
        "authored max axis must survive:\n{first}"
    );
    assert!(
        first.contains("g.min(axis 1)"),
        "authored min axis must survive:\n{first}"
    );
    assert!(
        first.contains("g.argmax(axis 1)"),
        "authored argmax axis must survive:\n{first}"
    );
    assert!(
        first.contains("g.argmin(axis 1)"),
        "authored argmin axis must survive:\n{first}"
    );
    assert!(
        !first.contains("__axis"),
        "the expansion must not leak:\n{first}"
    );
    assert_eq!(first, emit(&first), "re-emission must be idempotent");
}

#[test]
fn for_coordinates_survive_reemission() {
    // `itera ex src apud [i] fixum x` — the coordinate binding is
    // loop-visible; dropping it breaks bodies that reference it.
    //
    // design note retired top-level `fixum`; the tensor binding moves inside
    // `incipit` (the coordinate spelling under test is unrelated to scope).
    let code = assert_idempotent(
        "incipit {\n    sit tensor<f32, [3]> linea ← vacua\n    itera ex linea apud [i] sit n {\n        scribe i\n    }\n}\n",
    );
    assert!(
        code.contains("itera ex linea apud [i] sit n"),
        "itera apud coordinates must survive:\n{code}"
    );
}

#[test]
fn nested_thread_metadata_survives_reemission() {
    // K8-R: each `filum` lane binder rides its own loop head; dropping or
    // moving one changes which iterations the independence proof composes.
    let code = assert_idempotent(
        "incipit {\n    varia tensor<signatus, [2]> rows ← vacua\n    varia tensor<signatus, [3]> cols ← vacua\n    varia tensor<signatus, [2, 3]> grid ← vacua\n    itera ex rows apud [i] filum lane sit row {\n        itera ex cols apud [j] filum lane sit col {\n            grid[[i, j]] ← row + col\n        }\n    }\n}\n",
    );
    assert!(
        code.contains("itera ex rows apud [i] filum lane sit row")
            && code.contains("itera ex cols apud [j] filum lane sit col"),
        "nested filum lane binders must survive:\n{code}"
    );
}

#[test]
fn scalar_math_and_vector_lift_survive_reemission() {
    // A2-LIFT: the scalar math method keeps its spelling, and the vector
    // operators keep their operand order and parentheses (`s - v` is not
    // `v - s`; `-(v * s)` is not `(-v) * s`).
    let code = assert_idempotent(
        "functio f(f32 x, vector<f32, magnitudo 3> v) → vector<f32, magnitudo 3> {\n    redde x.sqrt() - (v * x.sin()) / x\n}\nfunctio g(f32 x, vector<f32, magnitudo 3> v) → vector<f32, magnitudo 3> {\n    redde -(v + x)\n}\n",
    );
    assert!(
        code.contains("x.sqrt()") && code.contains("x.sin()"),
        "scalar math methods must survive:\n{code}"
    );
    assert!(
        code.contains("x.sqrt() - (v * x.sin()) / x")
            || code.contains("x.sqrt() - v * x.sin() / x"),
        "vector lift operand order must survive:\n{code}"
    );
    assert!(
        code.contains("-(v + x)"),
        "negated sum keeps its parentheses:\n{code}"
    );
}

#[test]
fn radical_glyphs_survive_reemission_on_scalar_and_tensor() {
    // `√`, `∛` and `∜` are prefix sugar for the sqrt/cbrt method twins and the
    // nested sqrt pair; re-emission keeps each authored glyph (the fourth root
    // never prints as `radix().sqrt()`), and a nested authored `√ √ x` stays
    // two square roots.
    let code = assert_idempotent(
        "functio s(f32 x) → f32 {\n    redde √ x + ∛ x + ∜ x\n}\nfunctio t(tensor<f32, [3]> v) → tensor<f32, [3]> {\n    redde √ v + ∛ v + ∜ v\n}\nfunctio u(f32 x) → f32 {\n    redde √ √ x\n}\nfunctio w(f32 x) → f32 {\n    redde ∜ (x + 1.0)\n}\n",
    );
    for expected in [
        "redde √ x + ∛ x + ∜ x",
        "redde √ v + ∛ v + ∜ v",
        "redde √ √ x",
        "redde ∜ (x + 1.0)",
    ] {
        assert!(
            code.contains(expected),
            "`{expected}` must survive:\n{code}"
        );
    }
    assert!(
        !code.contains("radix().sqrt()"),
        "∜ must not respell as nested roots:\n{code}"
    );
}

#[test]
fn template_hole_labels_survive_reemission() {
    // `§{label}` holes lower to the positional `§` form; re-emission restores
    // the authored template text and, for labeled actuals, the labels in
    // authored order. Repeated labels, numbered, plain and mixed holes all
    // keep their text.
    let source = concat!(
        "functio f() → textus {\n",
        "    sit textus labeled ← \"§{greet} §{who}\"(who: \"mundus\", greet: \"salve\")\n",
        "    sit textus repeated ← \"§{n} et §{n}\"(n: \"x\")\n",
        "    sit textus erased ← \"§{greet} mundus\"(\"salve\")\n",
        "    sit textus mixed ← \"§{greet} §\"(\"salve\", \"mundus\")\n",
        "    sit textus numbered ← \"§1 et §0 et §0\"(\"a\", \"b\")\n",
        "    sit textus plain ← \"§ et §\"(\"a\", \"b\")\n",
        "    sit _ captured ← `ubi id = §{id}`(id: \"42\")\n",
        "    redde labeled\n",
        "}\n",
    );
    let code = assert_idempotent(source);
    for expected in [
        "\"§{greet} §{who}\"(who: \"mundus\", greet: \"salve\")",
        "\"§{n} et §{n}\"(n: \"x\")",
        "\"§{greet} mundus\"(\"salve\")",
        "\"§{greet} §\"(\"salve\", \"mundus\")",
        "\"§1 et §0 et §0\"(\"a\", \"b\")",
        "\"§ et §\"(\"a\", \"b\")",
        "`ubi id = §{id}`(id: \"42\")",
    ] {
        assert!(
            code.contains(expected),
            "`{expected}` must survive:\n{code}"
        );
    }
}

#[test]
fn reduction_sum_reemits_source_shape() {
    let code = assert_idempotent(
        "functio total(tensor<f32, [8]> a) → f32 {\n    redde reducta via summa ex a apud [i] sit s { redde s }\n}\n",
    );
    assert!(
        code.contains("∑ ex a apud [i] sit s ∴ s"),
        "sum reduction with body must re-emit with glyph head and compact body:\n{code}"
    );
}

#[test]
fn reduction_max_coalesce_reemits_as_the_general_operator() {
    // Ruling 2026-11-12 item 5: the `vel` after the reduction is the ordinary operator on its
    // optional result; the parenthesized source stays a single operand.
    let code = assert_idempotent(
        "functio peak<magnitudo N>(tensor<f32, [N]> row, tensor<f32, [N]> scale) → f32 {\n    redde reducta via maxima ex (row ⊙ scale) vel 0.0\n}\n",
    );
    assert!(
        code.contains("reducta via maxima ex (row ⊙ scale) vel 0.0"),
        "the source and the general coalesce must survive:\n{code}"
    );
}

#[test]
fn reduction_max_parenthesizes_binary_source_without_a_fallback() {
    let code = assert_idempotent(
        "functio peak(tensor<f32, [4]> row, tensor<f32, [4]> scale) → f32 ∪ nihil {\n    redde reducta via maxima ex (row ⊙ scale)\n}\n",
    );
    assert!(
        code.contains("reducta via maxima ex (row ⊙ scale)"),
        "extremum source must stay grouped:\n{code}"
    );
}

#[test]
fn reduction_as_a_binary_operand_needs_no_grouping() {
    // Ruling 2026-11-16: the source is tight, so an operator after the reduction applies to
    // its result and the reduction prints as a bare operand.
    let code = assert_idempotent(
        "functio mean(tensor<f32, [4]> row) → f32 {\n    redde (reducta via summa ex row) / 4.0\n}\n",
    );
    assert!(
        code.contains("redde reducta via summa ex row / 4.0"),
        "a reduction is a bare operand:\n{code}"
    );
}

#[test]
fn inference_hole_locals_stay_holes() {
    // `sit x ← …` must not materialize the inferred type: a materialized
    // bounded-list annotation narrows later spread legality on re-check.
    //
    // design note retired top-level `fixum`; this binding moves inside `incipit`
    // (the hole spelling under test is unrelated to item vs. local scope).
    let code = assert_idempotent("incipit {\n    sit _ numeri ← [1, 2, 3]\n    scribe numeri\n}\n");
    assert!(
        code.contains("sit _ numeri ←"),
        "inference hole must stay a hole:\n{code}"
    );
}

#[test]
fn record_authored_type_stays_stable_after_witness_normalization() {
    // Record fields are stored in canonical map order, while authored ratio
    // children retain source order. Re-emission must normalize both analyses
    // without changing the authored ratio declaration.
    //
    // design note retired top-level `fixum`; this binding moves inside `incipit`
    // (the ratio-type spelling under test is unrelated to item vs. local scope).
    let code = assert_idempotent(
        "incipit {\n    sit ratio<g: f32, w: numerus> point ← ratio<g: f32, w: numerus> { g = 1.0, w = 2 }\n    scribe point.g\n    scribe point.w\n}\n",
    );
    assert!(
        code.contains("ratio<g: f32, w: numerus> point"),
        "ratio authored type must survive witness normalization:\n{code}"
    );
}

#[test]
fn union_hole_locals_stay_union_holes() {
    // `var ∪ x` keeps accepting flow members; materializing the solved
    // union would freeze it.
    let pack_path = crate::locale::workspace_locale_pack_path("en");
    let pack =
        crate::locale::LocalePack::from_toml_path(&pack_path).expect("installed en pack loads");
    let session = Session::new(Config::default().with_latin_locale().with_locale_pack(pack));
    let result = reemit_faber(
        &session,
        session
            .config
            .locale_pack
            .as_ref()
            .expect("emission locale pack"),
        "union-hole.fab",
        "main {\n    mut ∪ mixed ← 1\n    mixed ← \"salve\"\n}\n",
    );
    assert!(
        result.success(),
        "{:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let code = result.output.expect("emit").code;
    assert!(
        code.contains("mut ∪ mixed ←"),
        "union hole must stay a union hole:\n{code}"
    );
}

#[test]
fn unstable_availability_projects_through_en_pack() {
    // The availability family is a contextual keyword: `unstable` under en.
    let pack_path = crate::locale::workspace_locale_pack_path("en");
    let pack =
        crate::locale::LocalePack::from_toml_path(&pack_path).expect("installed en pack loads");
    let session = Session::new(Config::default().with_latin_locale().with_locale_pack(pack));
    let result = reemit_faber(
        &session,
        session
            .config
            .locale_pack
            .as_ref()
            .expect("emission locale pack"),
        "nondum.fab",
        "interface tempus {\n  @ unstable { target = rs, ratio = \"not implemented\" }\n  fn siste(signed handle) → void\n}\n",
    );
    assert!(
        result.success(),
        "{:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let code = result.output.expect("emit").code;
    assert!(
        code.contains("@ unstable {"),
        "nondum must surface-project under en:\n{code}"
    );
}

#[test]
fn shared_annotation_round_trips_each_locale_spelling() {
    // la fixture: `@ commune` stays `@ commune`.
    let la =
        assert_idempotent("discretio E {\n    @ commune\n    textus nuntius\n\n    Malum\n}\n");
    assert!(
        la.contains("@ commune"),
        "la commune must stay commune:\n{la}"
    );
    assert!(
        !la.contains("@ commune { }"),
        "commune is a bare marker:\n{la}"
    );

    // en fixture: `@ shared` stays `@ shared` — a Latin word in an en file is
    // illegal surface (sealed locales).
    let pack_path = crate::locale::workspace_locale_pack_path("en");
    let pack =
        crate::locale::LocalePack::from_toml_path(&pack_path).expect("installed en pack loads");
    let session = Session::new(Config::default().with_latin_locale().with_locale_pack(pack));
    let result = reemit_faber(
        &session,
        session
            .config
            .locale_pack
            .as_ref()
            .expect("emission locale pack"),
        "commune-en.fab",
        "union E {\n    @ shared\n    string message\n\n    Bad\n}\n",
    );
    assert!(
        result.success(),
        "{:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let code = result.output.expect("emit").code;
    assert!(
        code.contains("@ shared"),
        "en commune must project to shared:\n{code}"
    );
    assert!(
        !code.contains("@ commune"),
        "Latin spelling is illegal en surface:\n{code}"
    );
}

#[test]
fn require_throw_guards_re_sugar() {
    // `requirit <cond> iace variant …` re-emits in guard form, not as the
    // desugared `si non (…) { iace … }`.
    let code = assert_idempotent(
        "discretio Err {\n    Malum {\n        textus nuntius\n    }\n}\n\nfunctio probe(signatus x) → signatus ⇥ Err {\n    requirit x ≽ 1 iace finge Malum { nuntius = \"parvum\" }\n    redde x\n}\n",
    );
    assert!(
        code.contains("requirit x ≽ 1 iace"),
        "require guard must re-sugar:\n{code}"
    );
    assert!(
        !code.contains("si non"),
        "desugared conditional must not surface:\n{code}"
    );
}

#[test]
fn authored_negated_conditional_stays_braced() {
    // A structurally identical authored `si non … { iace … }` must NOT be
    // re-sugared into a guard — only lowered guards carry the marker.
    let code = assert_idempotent(
        "discretio Err {\n    Malum {\n        textus nuntius\n    }\n}\n\nfunctio probe(signatus x) → signatus ⇥ Err {\n    si ¬ (x ≽ 1) {\n        iace finge Malum { nuntius = \"parvum\" }\n    }\n    redde x\n}\n",
    );
    assert!(
        code.contains("si ¬ (x ≽ 1)"),
        "authored negated conditional must stay braced:\n{code}"
    );
    assert!(
        !code.contains("requirit"),
        "authored si must not become a guard:\n{code}"
    );
}

#[test]
fn require_comparison_direction_is_preserved() {
    // The guard condition re-emits with its authored operator; no
    // canonicalization to a negated opposite direction.
    let code = assert_idempotent(
        "discretio Err {\n    Malum {\n        textus nuntius\n    }\n}\n\nfunctio probe(signatus x) → signatus ⇥ Err {\n    requirit x ≺ 10 iace finge Malum { nuntius = \"nimium\" }\n    redde x\n}\n",
    );
    assert!(
        code.contains("requirit x ≺ 10 iace"),
        "authored comparison direction must survive:\n{code}"
    );
}

#[test]
fn ambiguous_local_variant_guard_qualifies_with_union() {
    // Two local unions sharing a variant name: the bare guard payload would
    // re-parse ambiguously (SEM001/SEM008 on gradus qwen35moe.fab), so the
    // union-qualified two-part spelling re-emits exactly where authored.
    let code = assert_idempotent(
        "discretio Err {\n    Malum {\n        textus nuntius\n    }\n}\n\ndiscretio AliudErr {\n    Malum {\n        textus nuntius\n    }\n}\n\nfunctio probe(signatus x) → signatus ⇥ Err {\n    requirit x ≽ 1 iace finge Err.Malum { nuntius = \"parvum\" }\n    redde x\n}\n",
    );
    assert!(
        code.contains("iace finge Err.Malum { nuntius = \"parvum\" }"),
        "ambiguous variant must keep the union-qualified spelling:\n{code}"
    );
}

#[test]
fn authored_switch_vocabulary_round_trips() {
    // la fixture: authored `elige … casu … ceterum` keeps its vocabulary;
    // a bare wildcard arm never replaces the authored default.
    let la = assert_idempotent(
        "discretio Modus {\n    Parvum,\n    Magnum\n}\n\nfunctio nomen(Modus m) → textus {\n    elige m {\n        casu Parvum {\n            redde \"parvum\"\n        }\n        ceterum {\n            redde \"magnum\"\n        }\n    }\n}\n",
    );
    assert!(
        la.contains("elige m {"),
        "la elige head must survive:\n{la}"
    );
    assert!(
        la.contains("ceterum {"),
        "la ceterum default must survive:\n{la}"
    );
    assert!(
        !la.contains("casu _"),
        "wildcard arm must not replace ceterum:\n{la}"
    );

    // en fixture: `switch`/`default` surface spellings project through the
    // en pack and round-trip as authored.
    let pack_path = crate::locale::workspace_locale_pack_path("en");
    let pack =
        crate::locale::LocalePack::from_toml_path(&pack_path).expect("installed en pack loads");
    let session = Session::new(Config::default().with_latin_locale().with_locale_pack(pack));
    let result = reemit_faber(
        &session,
        session
            .config
            .locale_pack
            .as_ref()
            .expect("emission locale pack"),
        "switch-en.fab",
        "union Mode {\n    Small,\n    Big\n}\n\nfn name(Mode m) → string {\n    switch m {\n        case Small {\n            return \"small\"\n        }\n        default {\n            return \"big\"\n        }\n    }\n}\n",
    );
    assert!(
        result.success(),
        "{:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let code = result.output.expect("emit").code;
    assert!(
        code.contains("switch m {"),
        "en switch head must survive:\n{code}"
    );
    assert!(
        code.contains("default {"),
        "en default arm must survive:\n{code}"
    );
    assert!(
        !code.contains("match m {"),
        "switch must not canonicalize to match:\n{code}"
    );
    assert!(
        !code.contains("case _"),
        "default must not become case _:\n{code}"
    );
}

#[test]
fn authored_match_wildcard_arm_stays_case() {
    // The mirror contract: an authored `discerne` with a wildcard arm keeps
    // `casu _`; only authored `elige` re-sugars a trailing wildcard to the
    // default spelling.
    let code = assert_idempotent(
        "discretio Modus {\n    Parvum,\n    Magnum\n}\n\nfunctio nomen(Modus m) → textus {\n    discerne m {\n        casu Parvum {\n            redde \"parvum\"\n        }\n        casu _ {\n            redde \"magnum\"\n        }\n    }\n}\n",
    );
    assert!(
        code.contains("casu _ {"),
        "authored wildcard arm must stay casu _:\n{code}"
    );
    assert!(
        !code.contains("ceterum"),
        "discernere must not gain a default:\n{code}"
    );
}

#[test]
fn discard_binding_round_trips() {
    // la fixture: `sit T ? ← expr` is a discard binding, not a bare effect
    // call; the arrow count must survive (gradus generation.fab elision).
    let la = assert_idempotent(
        "functio vacua() → signatus {\n    sit signatus ? ← 6 * 7\n    redde 1\n}\n",
    );
    assert!(
        la.contains("sit signatus ? ← 6 * 7"),
        "la discard binding must survive:\n{la}"
    );

    // en fixture: `let T ? ← expr` keeps the authored declaration form.
    let pack_path = crate::locale::workspace_locale_pack_path("en");
    let pack =
        crate::locale::LocalePack::from_toml_path(&pack_path).expect("installed en pack loads");
    let session = Session::new(Config::default().with_latin_locale().with_locale_pack(pack));
    let result = reemit_faber(
        &session,
        session
            .config
            .locale_pack
            .as_ref()
            .expect("emission locale pack"),
        "discard-en.fab",
        "fn probe() → signed {\n    let signed ? ← 6 * 7\n    return 1\n}\n",
    );
    assert!(
        result.success(),
        "{:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let code = result.output.expect("emit").code;
    assert!(
        code.contains("let signed ? ← 6 * 7"),
        "en discard binding must survive:\n{code}"
    );
}

#[test]
fn typed_discard_convert_round_trip() {
    let en =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("en pack loads");
    let la = crate::locale::latin_locale_pack();
    let de =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("de"))
            .expect("de pack loads");

    let session_for = |pack: &crate::locale::LocalePack| {
        Session::new(
            Config::default()
                .with_latin_locale()
                .with_resolved_locale_pack(pack.clone()),
        )
    };
    let convert = |from_pack: &crate::locale::LocalePack,
                   to_pack: &crate::locale::LocalePack,
                   label: &str,
                   input: &str|
     -> String {
        let session = session_for(from_pack);
        let result = reemit_faber(&session, to_pack, label, input);
        assert!(
            result.success(),
            "{label} ({} -> {}) failed: {:?}",
            from_pack.metadata.id,
            to_pack.metadata.id,
            result
                .diagnostics
                .iter()
                .map(|diag| (diag.diagnostic_id, diag.args.clone()))
                .collect::<Vec<_>>()
        );
        result.output.expect("re-emitted source").code
    };

    // Exact prior work reproducer: `let int ? ← foo + 1` wraps `foo + 1` in
    // an implicit store during typecheck; both same-locale format and cross-
    // locale conversion must preserve the typed discard without E0044.
    let minimal = "main {\n    let signed foo ← 7\n    let signed ? ← foo + 1\n}\n";
    let minimal_en = convert(&en, &en, "minimal-en.fab", minimal);
    assert!(
        minimal_en.contains("let signed ? ← foo + 1"),
        "{minimal_en}"
    );
    assert_eq!(convert(&en, &en, "minimal-en.fab", &minimal_en), minimal_en);

    let minimal_la = convert(&en, &la, "minimal-la.fab", minimal);
    assert!(
        minimal_la.contains("sit signatus ? ← foo + 1"),
        "{minimal_la}"
    );
    assert_eq!(
        convert(&la, &en, "minimal-la-en.fab", &minimal_la),
        minimal_en
    );

    let minimal_de = convert(&en, &de, "minimal-de.fab", minimal);
    assert!(
        minimal_de.contains("sei ganzzahl ? ← foo + 1"),
        "{minimal_de}"
    );
    assert_eq!(
        convert(&de, &en, "minimal-de-en.fab", &minimal_de),
        minimal_en
    );

    // Broad matrix covering implicit-store, `inf`-widening, rounding, inferred
    // (`_`), await (`↢` and `← await`), destructuring `?`, and comments across
    // `en -> la -> en` and `en -> de -> en`.
    let full = "\
fn fetch() async → signed {
    return 7
}

main async {
    let signed foo ← 7
    let u8 b ← 1
    let d64 da ← 1.5
    let d64 db ← 2.5
    let f64 frac ← 3.2
    let list<signed> pair ← [1, 2]
    # leading discard comment
    let signed ? ← foo + 1 # inline discard comment
    let u8 ? ← b + 1
    let d64 ? ← da + db
    let inf ? ← foo + 1
    let inf ? ← foo ↦ signed
    let inf ? ← foo ∷ signed
    let signed ? ← ⌊frac⌋
    let _ ? ← foo + 1
    let _ ? ← da + db
    let signed ? ↢ fetch()
    let signed ? ← await fetch()
    let _ ? ↢ fetch()
    let _ ? ← await fetch()
    let [first, ?] ← pair
    print first
}
";
    let full_en = convert(&en, &en, "full-en.fab", full);
    for expected in [
        "# leading discard comment",
        "let signed ? ← foo + 1 # inline discard comment",
        "let u8 ? ← b + 1",
        "let d64 ? ← da + db",
        "let inf ? ← foo + 1",
        "let inf ? ← foo ↦ signed",
        "let inf ? ← foo ∷ int",
        "let signed ? ← ⌊frac⌋",
        "let _ ? ← foo + 1",
        "let _ ? ← da + db",
        "let signed ? ↢ fetch()",
        "let signed ? ← await fetch()",
        "let _ ? ↢ fetch()",
        "let _ ? ← await fetch()",
        "let [first, ?] ← pair",
    ] {
        assert!(
            full_en.contains(expected),
            "en format missing `{expected}`:\n{full_en}"
        );
    }
    assert_eq!(
        convert(&en, &en, "full-en.fab", &full_en),
        full_en,
        "en discard formatting must be idempotent"
    );

    let full_la = convert(&en, &la, "full-la.fab", full);
    for expected in [
        "sit signatus ? ← foo + 1 # inline discard comment",
        "sit u8 ? ← b + 1",
        "sit d64 ? ← da + db",
        "sit inf ? ← foo + 1",
        "sit inf ? ← foo ↦ signatus",
        "sit inf ? ← foo ∷ numerus",
        "sit signatus ? ← ⌊frac⌋",
        "sit _ ? ← foo + 1",
        "sit _ ? ← da + db",
        "sit signatus ? ↢ fetch()",
        "sit signatus ? ← exspecta fetch()",
        "sit _ ? ↢ fetch()",
        "sit _ ? ← exspecta fetch()",
        "sit [first, ?] ← pair",
    ] {
        assert!(
            full_la.contains(expected),
            "la convert missing `{expected}`:\n{full_la}"
        );
    }
    assert_eq!(
        convert(&la, &en, "full-la-en.fab", &full_la),
        full_en,
        "en -> la -> en must round-trip cleanly"
    );

    let full_de = convert(&en, &de, "full-de.fab", full);
    for expected in [
        "sei ganzzahl ? ← foo + 1 # inline discard comment",
        "sei u8 ? ← b + 1",
        "sei d64 ? ← da + db",
        "sei inf ? ← foo + 1",
        "sei inf ? ← foo ↦ ganzzahl",
        "sei inf ? ← foo ∷ ganzzahl",
        "sei ganzzahl ? ← ⌊frac⌋",
        "sei _ ? ← foo + 1",
        "sei _ ? ← da + db",
        "sei ganzzahl ? ↢ fetch()",
        "sei ganzzahl ? ← warte fetch()",
        "sei _ ? ↢ fetch()",
        "sei _ ? ← warte fetch()",
        "sei [first, ?] ← pair",
    ] {
        assert!(
            full_de.contains(expected),
            "de convert missing `{expected}`:\n{full_de}"
        );
    }
    assert_eq!(
        convert(&de, &en, "full-de-en.fab", &full_de),
        full_en,
        "en -> de -> en must round-trip cleanly"
    );

    // `let T ? ↤ expr` is refused at parse time (no concrete conversion destination).
    let convert_store_discard = "main {\n    let f64 x ← 1.5\n    let signed ? ↤ x\n}\n";
    let rejected = reemit_faber(
        &session_for(&en),
        &la,
        "convert-store-discard.fab",
        convert_store_discard,
    );
    assert!(!rejected.success());
    assert!(
        rejected
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id
                == Some(DiagnosticId::ConversionAssignRequiresConcreteType)),
        "expected ConversionAssignRequiresConcreteType, got: {:?}",
        rejected
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
}

#[test]
fn await_composed_forms_keep_their_authored_surface() {
    let code = assert_idempotent(
        "functio fetch() fiet → signatus {\n    redde 7\n}\n\nfunctio stream() flumen → signatus {\n    sit signatus first ↢ fetch()\n    cede first\n}\n\nfunctio forward() fiet → signatus {\n    redde exspecta fetch()\n}\n\nincipit fiet {\n    sit signatus arrow ↢ fetch()\n    varia signatus mutable ↢ forward()\n    sit signatus ? ↢ fetch()\n    nota arrow + mutable\n}\n",
    );
    assert!(
        code.contains("functio stream() flumen → signatus"),
        "composed async generator posture must survive:\n{code}"
    );
    assert!(
        code.contains("redde exspecta fetch()"),
        "composed await-return must survive:\n{code}"
    );
    assert!(
        code.contains("incipit fiet {"),
        "composed async entry must survive:\n{code}"
    );
    assert!(
        code.contains("sit signatus arrow ↢ fetch()"),
        "immutable await-directed assignment must survive:\n{code}"
    );
    assert!(
        code.contains("varia signatus mutable ↢ forward()"),
        "mutable await-directed assignment must survive:\n{code}"
    );
    assert!(
        code.contains("sit signatus ? ↢ fetch()"),
        "discard await-directed assignment must survive:\n{code}"
    );
}

#[test]
fn composed_async_surface_round_trips_across_locales() {
    // prior work / prior work: la -> en -> la (and la -> zh-Hans -> la) conversion
    // of the full composed async surface succeeds without CODEGEN006 and
    // preserves the composed forms in every locale.
    let la_source = "\
functio fetch() fiet → signatus {
    redde 7
}

functio stream() flumen → signatus {
    sit signatus first ↢ fetch()
    cede first
}

functio forward() fiet → signatus {
    redde exspecta fetch()
}

incipit fiet {
    sit signatus a ↢ fetch()
    varia signatus b ↢ forward()
    sit signatus ? ↢ fetch()
    exspecta fetch()
    nota a + b
}
";
    let la_pack = crate::locale::latin_locale_pack();
    let en_pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("installed en pack loads");
    let zh_pack = crate::locale::LocalePack::from_toml_path(
        crate::locale::workspace_locale_pack_path("zh-Hans"),
    )
    .expect("installed zh-Hans pack loads");

    let convert = |source_pack: &crate::locale::LocalePack,
                   target_pack: &crate::locale::LocalePack,
                   label: &str,
                   src: &str|
     -> String {
        let session = Session::new(
            Config::default()
                .with_latin_locale()
                .with_resolved_locale_pack(source_pack.clone()),
        );
        let result = reemit_faber(&session, target_pack, label, src);
        assert!(
            result.success(),
            "{label} conversion failed: {:?}",
            result
                .diagnostics
                .iter()
                .map(|diag| (diag.diagnostic_id, diag.args.clone()))
                .collect::<Vec<_>>()
        );
        result.output.expect("converted source").code
    };

    // la -> en
    let en_code = convert(&la_pack, &en_pack, "async-la-to-en.fab", la_source);
    for needle in [
        "fn stream() stream → signed",
        "return await fetch()",
        "main async {",
        "let signed a ↢ fetch()",
        "mut signed b ↢ forward()",
        "let signed ? ↢ fetch()",
        "await fetch()",
    ] {
        assert!(
            en_code.contains(needle),
            "la->en output missing `{needle}`:\n{en_code}"
        );
    }

    // en -> la
    let back_la_from_en = convert(&en_pack, &la_pack, "async-en-to-la.fab", &en_code);
    for needle in [
        "functio stream() flumen → signatus",
        "redde exspecta fetch()",
        "incipit fiet {",
        "sit signatus a ↢ fetch()",
        "varia signatus b ↢ forward()",
        "sit signatus ? ↢ fetch()",
        "exspecta fetch()",
    ] {
        assert!(
            back_la_from_en.contains(needle),
            "en->la output missing `{needle}`:\n{back_la_from_en}"
        );
    }

    // la -> zh-Hans -> la
    let zh_code = convert(&la_pack, &zh_pack, "async-la-to-zh.fab", la_source);
    let back_la_from_zh = convert(&zh_pack, &la_pack, "async-zh-to-la.fab", &zh_code);
    assert_eq!(
        back_la_from_zh, back_la_from_en,
        "la->zh-Hans->la must match la->en->la canonical output"
    );
}

#[test]
fn enum_enum_round_trips_discriminants() {
    // la note: the la-surface `ordo` declaration does not register in this
    // build (pre-existing SEM001 on the declaration alone), so the fixture is
    // en-only — the surface keyword and discriminant emission are shared.
    // en fixture: `enum` surface spelling with discriminants round-trips.
    let pack_path = crate::locale::workspace_locale_pack_path("en");
    let pack =
        crate::locale::LocalePack::from_toml_path(&pack_path).expect("installed en pack loads");
    let session = Session::new(Config::default().with_latin_locale().with_locale_pack(pack));
    let result = reemit_faber(
        &session,
        session
            .config
            .locale_pack
            .as_ref()
            .expect("emission locale pack"),
        "ordo-en.fab",
        "enum Level {\n    One = 1,\n    Two = 2\n}\n\nmain {\n    let Level level ← One\n    print level\n}\n",
    );
    assert!(
        result.success(),
        "{:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let code = result.output.expect("emit").code;
    assert!(
        code.contains("enum Level {"),
        "en enum head must survive:\n{code}"
    );
    assert!(
        code.contains("One = 1,"),
        "en discriminant must survive:\n{code}"
    );
    assert!(
        !code.contains("union Level"),
        "enum must not become union:\n{code}"
    );
}

#[test]
fn array_destructuring_reemits_as_pattern() {
    let source = "incipit {\n    sit _ xs ← [1, 2, 3, 4]\n    sit [a, ?, ceteri r] ← xs\n    varia [c, d] ← [5, 6]\n    nota a\n    nota r\n    nota c + d\n}\n";
    let emitted = assert_idempotent(source);
    assert!(emitted.contains("sit [a, ?, ceteri r] ← xs\n"), "{emitted}");
    assert!(emitted.contains("varia [c, d] ← [5, 6]\n"), "{emitted}");
    assert!(!emitted.contains("__destructura"), "{emitted}");
}

#[test]
fn object_destructuring_reemits_as_pattern() {
    let source = "genus Punctum {\n    varia signatus x\n    varia signatus y\n}\nfunctio fac() → Punctum {\n    redde Punctum { x = 1, y = 2 }\n}\nincipit {\n    sit {x, y ut z} ← fac()\n    nota x + z\n}\n";
    let emitted = assert_idempotent(source);
    assert!(emitted.contains("sit {x, y ut z} ← fac()\n"), "{emitted}");
}

#[test]
fn for_destructuring_binder_reemits_as_pattern() {
    let source = "incipit {\n    sit _ m ← [[1, 2, 3], [4, 5, 6]]\n    itera ex m sit [caput, ceteri cauda] {\n        nota caput\n        nota cauda\n    }\n}\n";
    let emitted = assert_idempotent(source);
    assert!(
        emitted.contains("itera ex m sit [caput, ceteri cauda] {\n"),
        "{emitted}"
    );
    assert!(!emitted.contains("__itera_element"), "{emitted}");
}

#[test]
fn enum_members_keep_their_authored_qualification() {
    let source = "ordo Color {\n    rubrum,\n    viridis\n}\n\nincipit {\n    sit Color color ← Color.rubrum\n    sit Color bare ← viridis\n    elige color {\n        casu Color.rubrum {\n            nota \"rubrum\"\n        }\n        casu viridis {\n            nota \"viridis\"\n        }\n    }\n    nota bare\n}\n";
    let emitted = assert_idempotent(source);
    assert!(emitted.contains("ordo Color {"), "{emitted}");
    assert!(
        emitted.contains("sit Color color ← Color.rubrum"),
        "{emitted}"
    );
    assert!(emitted.contains("casu Color.rubrum {"), "{emitted}");
}

#[test]
fn canonical_revalidation_refuses_an_emitter_that_changes_meaning() {
    let source = "functio duplex(signatus x) → signatus {\n    redde x + x\n}\n";
    let latin = crate::locale::latin_locale_pack();
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_locale_pack(latin.clone()),
    );
    let prepared = prepare_program_module_for_name("meaning.fab", source, &session)
        .expect("prepare meaning source");
    let analysis = analyze_source(
        &prepared.session,
        "meaning.fab",
        source,
        AnalyzeRequest {
            cli_program: None,
            contract: prepared.contract,
        },
    )
    .expect("analyze meaning source");
    let output = reemit_faber(
        &session,
        session
            .config
            .locale_pack
            .as_ref()
            .expect("emission locale pack"),
        "meaning.fab",
        source,
    );
    assert!(
        output.success(),
        "faithful source must pass: {:?}",
        output.diagnostics
    );
    let emitted = output.output.expect("faithful output").code;
    assert!(emitted.contains("x + x"), "{emitted}");

    // A deliberately broken emitter: same shape, same types, other meaning.
    let broken = emitted.replace("x + x", "x * x");
    let diagnostic = crate::compile::revalidate_emitted_output(
        &session,
        "meaning.fab",
        &broken,
        &analysis,
        &latin,
    )
    .expect_err("an emitter that changes meaning must be refused");
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(DiagnosticId::HirMeaningDiverged)
    );
    assert_eq!(
        diagnostic
            .args
            .iter()
            .find(|arg| arg.name == "segment")
            .map(|arg| arg.value.as_str()),
        Some("item 0 (duplex)")
    );
}

#[test]
fn canonical_revalidation_accepts_layout_only_changes() {
    let source = "functio duplex(signatus x) → signatus {\n    redde x + x\n}\n";
    let latin = crate::locale::latin_locale_pack();
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_locale_pack(latin.clone()),
    );
    let prepared = prepare_program_module_for_name("layout.fab", source, &session)
        .expect("prepare layout source");
    let analysis = analyze_source(
        &prepared.session,
        "layout.fab",
        source,
        AnalyzeRequest {
            cli_program: None,
            contract: prepared.contract,
        },
    )
    .expect("analyze layout source");
    let relaid = "# comment\n\nfunctio duplex(signatus x) → signatus { redde (x + x) }\n";
    crate::compile::revalidate_emitted_output(&session, "layout.fab", relaid, &analysis, &latin)
        .expect("layout, trivia, and redundant parentheses do not change meaning");
}

/// Canonical re-emission spells the `scribe` output alias as `nota`, so the
/// meaning fingerprint must treat the two output kinds as the same operation.
#[test]
fn canonical_revalidation_accepts_scribe_spelled_as_nota() {
    let source = "incipit {\n    scribe 1\n}\n";
    let latin = crate::locale::latin_locale_pack();
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_locale_pack(latin.clone()),
    );
    let prepared = prepare_program_module_for_name("scribe.fab", source, &session)
        .expect("prepare scribe source");
    let analysis = analyze_source(
        &prepared.session,
        "scribe.fab",
        source,
        AnalyzeRequest {
            cli_program: None,
            contract: prepared.contract,
        },
    )
    .expect("analyze scribe source");
    let emitted = "incipit {\n    nota 1\n}\n";
    let reemitted = emit_once(source);
    assert!(reemitted.contains("nota 1"), "{reemitted}");
    crate::compile::revalidate_emitted_output(&session, "scribe.fab", emitted, &analysis, &latin)
        .expect("`scribe` and `nota` are the same output operation");
}

/// Both passes include the unmodified design note HIR meaning proof.
fn emit_closure_body_twice(source: &str, locale: &str) -> String {
    let pack = crate::locale::LocalePack::from_toml_path(
        crate::locale::workspace_locale_pack_path(locale),
    )
    .expect("reader pack loads");
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_resolved_locale_pack(pack.clone()),
    );
    let emit = |source: &str| {
        let result = reemit_faber(&session, &pack, "closure.fab", source);
        assert!(result.success(), "{source}\n{:?}", result.diagnostics);
        result.output.expect("closure output").code
    };
    let first = emit(source);
    assert_eq!(emit(&first), first, "closure emission must be idempotent");
    first
}

#[test]
fn closure_body_breakability_blocks_round_trip_with_and_without_comments() {
    for (locale, function, ty, return_word) in [
        ("en", "fn", "int", "return"),
        ("la", "functio", "numerus", "redde"),
    ] {
        for params in [String::new(), format!("{ty} x"), format!("{ty} x, {ty} y")] {
            for comment in ["", "# lambda body\n"] {
                let source = format!(
                    "{function} f() {{ {function} ({params}) → {ty} {{\n{comment}{return_word} 1\n}} }}\n"
                );
                let emitted = emit_closure_body_twice(&source, locale);
                assert!(emitted.contains(&format!("{function} (")), "{emitted}");
                assert!(!emitted.contains('∴'), "{emitted}");
                assert_eq!(
                    emitted.matches("# lambda body").count(),
                    usize::from(!comment.is_empty()),
                    "{emitted}"
                );
            }
        }
    }
}

#[test]
fn closure_body_breakability_explicit_do_blocks_remain_nested() {
    for (locale, function, ty, return_word, fac) in [
        ("en", "fn", "int", "return", "do"),
        ("la", "functio", "numerus", "redde", "fac"),
    ] {
        let source = format!(
            "{function} f() {{ {function} () → {ty} {{ {fac} {{\n# lambda body\n{return_word} 1\n}} }} }}\n"
        );
        let emitted = emit_closure_body_twice(&source, locale);
        assert!(emitted.contains(&format!("{fac} {{")), "{emitted}");
        assert_eq!(emitted.matches("# lambda body").count(), 1, "{emitted}");
    }
}

#[test]
fn closure_body_breakability_revalidation_rejects_added_do_scope() {
    let source = "functio f() { functio () → signatus { redde 1 } }\n";
    let latin = crate::locale::latin_locale_pack();
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_locale_pack(latin.clone()),
    );
    let prepared =
        prepare_program_module_for_name("closure.fab", source, &session).expect("prepare closure");
    let analysis = analyze_source(
        &prepared.session,
        "closure.fab",
        source,
        AnalyzeRequest {
            cli_program: None,
            contract: prepared.contract,
        },
    )
    .expect("analyze closure");
    let changed = "functio f() { functio () → signatus { fac { redde 1 } } }\n";
    let diagnostic = crate::compile::revalidate_emitted_output(
        &session,
        "closure.fab",
        changed,
        &analysis,
        &latin,
    )
    .expect_err("adding a breakable closure scope changes HIR meaning");
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(DiagnosticId::HirMeaningDiverged)
    );
}

#[test]
fn plain_do_block_keeps_its_breakable_scope() {
    let source = "incipit {\n    varia signatus m ← 0\n    varia bivalens first ← verum\n    itera ∞ dum first aut m ≺ 6 {\n      first ← falsum\n      fac {\n        fac {\n            m ↑\n            si m ≽ 2 {\n                rumpe\n            }\n        }\n      }\n    }\n    nota m\n}\n";
    let emitted = assert_idempotent(source);
    assert_eq!(emitted.matches("fac {").count(), 2, "{emitted}");
}

#[test]
fn switch_attached_catch_stays_attached() {
    let source = "functio electio(bivalens malum) → signatus {\n    elige malum {\n        casu verum {\n            iace \"x\"\n        }\n        ceterum {\n            redde 2\n        }\n    } cape err {\n        redde 0\n    }\n}\n\nincipit {\n    nota electio(verum)\n}\n";
    let emitted = assert_idempotent(source);
    assert!(emitted.contains("} cape err {"), "{emitted}");
    assert!(!emitted.contains("fac {"), "{emitted}");
}

#[test]
fn float_literals_keep_their_authored_digits() {
    let source = "incipit {\n    sit fractus parvus ← 1e-5\n    sit fractus magnus ← 1.0e15\n    nota parvus, magnus\n}\n";
    let emitted = assert_idempotent(source);
    assert!(emitted.contains("← 1e-5"), "{emitted}");
    assert!(emitted.contains("← 1.0e15"), "{emitted}");
}

#[test]
fn record_field_order_is_not_a_meaning_change() {
    // The CLI args record is a field set keyed by analysis-local symbols; a
    // conversion that interns `verbose` before `nomen` must still prove the
    // same program.
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference/annotation/cli/cli.fab");
    let source = &fs::read_to_string(&path).expect("read corpus/reference/annotation/cli/cli.fab");
    let session = latin_source_session();
    let la =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
            .expect("installed la pack");
    let result = reemit_faber(&session, &la, "record-order.fab", source);
    assert!(
        result.success(),
        "{:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
}

#[test]
fn mixed_bare_and_qualified_variant_references_stay_provable() {
    // `casu Fons.Mala` is qualified while `finge Mala` is bare. The spelling
    // sidecar is keyed by variant, so the re-emitter falls back to bare for
    // both; the variant is the same, so the program is unchanged.
    let source = "discretio Fons {\n    Mala {\n        textus detail\n    }\n}\n\nfunctio fac_malam() → Fons {\n    redde finge Mala { detail = \"x\" }\n}\n\nfunctio lege(Fons fons) → textus {\n    discerne fons {\n        casu Fons.Mala sit detail {\n            redde detail\n        }\n    }\n}\n";
    assert_idempotent(source);
}

const FLOAT_SLOT_INTEGER_SOURCE: &str = "genus Intervallum {\n    sit fractus imum\n    sit fractus summum\n    functio medium() → fractus {\n        redde (ego.imum + ego.summum) ÷ 2\n    }\n}\n\nfunctio cubus() → Intervallum {\n    redde Intervallum { imum = 0, summum = 255 }\n}\n";

/// web3: an integer literal in a `fractus` slot is retyped to a float constant
/// by typecheck; its re-emitted `2.0` text re-parses as literal text. Both are
/// the same float, so conversion must succeed in every locale.
#[test]
fn integer_literal_in_float_slot_converts_to_every_locale() {
    let session = latin_source_session();
    for id in ["en", "la", "ar", "hi", "th-TH", "vi", "zh-Hans", "zh-Hant"] {
        let pack = crate::locale::LocalePack::from_toml_path(
            crate::locale::workspace_locale_pack_path(id),
        )
        .unwrap_or_else(|error| panic!("installed {id} pack should load: {error:?}"));
        let result = reemit_faber(&session, &pack, "float-slot.fab", FLOAT_SLOT_INTEGER_SOURCE);
        assert!(
            result.success(),
            "{id}: integer literal in a float slot must convert: {:?}",
            result
                .diagnostics
                .iter()
                .map(|diag| (diag.diagnostic_id, diag.args.clone()))
                .collect::<Vec<_>>()
        );
        let code = result.output.expect("converted output").code;
        assert!(
            code.contains("2.0") && code.contains("255.0"),
            "{id}: {code}"
        );
    }
}

/// The float-literal normalization compares values, not spellings: a
/// different float value in the emitted text is still refused.
#[test]
fn float_literal_normalization_still_refuses_a_different_value() {
    let latin = crate::locale::latin_locale_pack();
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_locale_pack(latin.clone()),
    );
    let prepared =
        prepare_program_module_for_name("float.fab", FLOAT_SLOT_INTEGER_SOURCE, &session)
            .expect("prepare float source");
    let analysis = analyze_source(
        &prepared.session,
        "float.fab",
        FLOAT_SLOT_INTEGER_SOURCE,
        AnalyzeRequest {
            cli_program: None,
            contract: prepared.contract,
        },
    )
    .expect("analyze float source");
    let faithful = emit_once(FLOAT_SLOT_INTEGER_SOURCE);
    crate::compile::revalidate_emitted_output(&session, "float.fab", &faithful, &analysis, &latin)
        .expect("the faithful re-emission is the same program");
    for (from, to) in [("255.0", "254.0"), ("÷ 2.0", "÷ 3.0")] {
        assert!(faithful.contains(from), "{faithful}");
        let changed = faithful.replace(from, to);
        let diagnostic = crate::compile::revalidate_emitted_output(
            &session,
            "float.fab",
            &changed,
            &analysis,
            &latin,
        )
        .expect_err("a different float value changes meaning");
        assert_eq!(
            diagnostic.diagnostic_id,
            Some(DiagnosticId::HirMeaningDiverged),
            "{from}"
        );
    }
}

#[test]
fn literal_only_float_expressions_keep_the_authors_text() {
    // F9 ruling 31 folds them for every compile; format and convert print the
    // author's expression, and the meaning re-validation still holds.
    let source = "incipit {\n    sit fractus c ← 0.1 + 0.2\n    sit fractus g ← (0.1 + 0.2) * 10.0\n    nota 1.0 / 3.0\n}\n";
    let emitted = assert_idempotent(source);
    for text in ["0.1 + 0.2", "(0.1 + 0.2) * 10.0", "1.0 / 3.0"] {
        assert!(emitted.contains(text), "{text}: {emitted}");
    }
}

#[test]
fn template_application_keeps_guillemets_when_the_text_holds_quotes() {
    // inf-json (U8b): a template with an embedded `"` must stay `«…»` in the
    // reader-locale emit, or the emitted text no longer lexes.
    let source = "incipit {\n    sit textus payload ← «{\"n\":§}»(\"7\")\n    nota payload\n}\n";
    let emitted = assert_idempotent(source);
    assert!(emitted.contains("«{\"n\":§}»(\"7\")"), "{emitted}");
}

/// A left operand of the same precedence regroups under the parser's left fold,
/// so `a + b - c` re-emits without parens. A leading `(` would otherwise read
/// as call syntax after a statement-head `nota`.
#[test]
fn same_precedence_left_chain_re_emits_without_parens() {
    let source = "incipit {\n    sit signatus m ← 9\n    nota m + 1 - 1\n    nota m - 1 - 1\n    nota m / 2 * 3\n    nota m - (1 - 1)\n}\n";
    let emitted = assert_idempotent(source);
    for expected in [
        "nota m + 1 - 1",
        "nota m - 1 - 1",
        "nota m / 2 * 3",
        "nota m - (1 - 1)",
    ] {
        assert!(
            emitted.contains(expected),
            "missing `{expected}` in:\n{emitted}"
        );
    }
}

/// Re-emitting `reshape` must not inject the builtin `forma` genus
/// (the meaning gate would refuse the file as `hir_meaning_diverged`).
#[test]
fn latin_reshape_method_is_not_a_shape_type_use() {
    let source = "incipit {\n    sit lista<f32> flat ← [1.0, 2.0, 3.0, 4.0]\n    sit tf32[2, 2] grid ← flat ↦ tf32[2, 2]\n    sit tensor<f32, [2, 2]> reshaped ← grid.reshape([_, 2])\n    nota reshaped.shape()\n}\n";
    let emitted = assert_idempotent(source);
    assert!(emitted.contains("grid.reshape([_, 2])"), "{emitted}");
}

/// A typed conversation `sermo<O, R>` keeps its authored type arguments: the
/// witness is the erased bare carrier, so only the authored form has them.
#[test]
fn typed_channel_annotation_keeps_its_arguments() {
    let source = "@ ad '@demo/numeri:twice'\nfunctio twice(signatus n) → signatus {\n    redde n * 2\n}\n\nincipit {\n    sit sermo<signatus, numerus> t ← ad '@demo/numeri:twice' (5)\n    sit sermo loose ← t\n    nota loose ↦ signatus\n}\n";
    let emitted = assert_idempotent(source);
    assert!(emitted.contains("sermo<signatus, numerus> t"), "{emitted}");
    assert!(emitted.contains("sermo loose"), "{emitted}");
}

/// Re-emits `source` at the English reader locale and asserts the output is a
/// fixed point; returns the first emission.
fn emit_en_idempotent(source: &str) -> String {
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap_or_else(|error| panic!("en pack loads: {error:?}"));
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_resolved_locale_pack(pack.clone()),
    );
    let emit = |input: &str| {
        let result = reemit_faber(&session, &pack, "inferred_constructor.fab", input);
        assert!(
            result.success(),
            "{:?}",
            result
                .diagnostics
                .iter()
                .map(|diag| diag.diagnostic_id)
                .collect::<Vec<_>>()
        );
        result.output.expect("emit should produce output").code
    };
    let first = emit(source);
    assert_eq!(first, emit(&first), "re-emission must be idempotent");
    first
}

#[test]
fn inferred_constructor_map_entries_reemit_as_the_hole() {
    let code =
        emit_en_idempotent("fn pondus() → map<string, int> {\n    return _ { \"x\": 7 }\n}\n");
    assert!(
        code.contains("return _ { \"x\": 7 }"),
        "map entries must re-emit as the hole:\n{code}"
    );
}

#[test]
fn inferred_constructor_empty_map_reemits_as_the_hole() {
    let code = emit_en_idempotent("fn f() → void {\n    mut map<string, int> m ← _ {}\n}\n");
    assert!(
        code.contains("m ← _ {}"),
        "empty map hole must re-emit as the hole:\n{code}"
    );
}

#[test]
fn inferred_constructor_tensor_zero_reemits_as_the_hole() {
    let code = emit_en_idempotent("fn f() → void {\n    mut tf32[2, 3] blank ← _ {}\n}\n");
    assert!(
        code.contains("blank ← _ {}"),
        "tensor zero hole must re-emit as the hole:\n{code}"
    );
}

#[test]
fn inferred_constructor_class_fields_reemit_as_the_hole() {
    let code = emit_en_idempotent(
        "class Punctum {\n    mut signed x = 0\n    mut signed y = 0\n}\n\nfn origo() → Punctum {\n    return _ { x = 7, y = 9 }\n}\n",
    );
    assert!(
        code.contains("return _ { x = 7, y = 9 }"),
        "genus hole must re-emit as the hole:\n{code}"
    );
}

#[test]
fn inferred_constructor_at_an_optional_slot_reemits_as_the_hole() {
    let code = emit_en_idempotent(
        "class Punctum {\n    mut signed x = 0\n    mut signed y = 0\n}\n\nfn origo() → Punctum ∪ none {\n    return _ { x = 7, y = 9 }\n}\n\nfn pondus() → map<string, int> ∪ none {\n    return _ { \"a\": 3 }\n}\n",
    );
    assert!(
        code.contains("return _ { x = 7, y = 9 }"),
        "optional genus hole must re-emit as the hole:\n{code}"
    );
    assert!(
        code.contains("return _ { \"a\": 3 }"),
        "optional map hole must re-emit as the hole:\n{code}"
    );
}

#[test]
fn first_reduction_reemits_with_meaning_intact() {
    let source = "functio elige(tf32[3] x) → fractus ∪ nihil {\n    redde reducta via prima ex x sit v { redde v ≻ 0.0 }\n}\n";
    let session = latin_source_session();
    let emit_pack = crate::locale::latin_locale_pack();
    let result = reemit_faber(&session, &emit_pack, "first_reduction.fab", source);
    assert!(
        result.success(),
        "re-emit refused: {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| (diag.diagnostic_id, &diag.args))
            .collect::<Vec<_>>()
    );
    let emitted = result.output.expect("emit should produce output").code;
    assert!(
        emitted.contains("reducta via prima ex x"),
        "first operator kept: {emitted}"
    );
}

#[test]
fn list_counts_re_emit_in_canonical_brackets() {
    // Legacy `magnitudo` (en `size`) list counts rewrite to canonical `[...]`.
    // The authored bounds and glyph survive while range-glyph spacing is
    // canonicalized: `[N]`, half-open `[2 ‥ 5]`, inclusive `[1 … ∞]`.
    let source = "functio f(lista<signatus, magnitudo 4> a, lista<signatus, magnitudo 2‥5> b, lista<signatus, magnitudo 1…∞> c) → signatus { redde 0 }\n";
    let emitted = assert_idempotent(source);
    assert!(emitted.contains("lista<signatus, [4]> a"), "{emitted}");
    assert!(emitted.contains("lista<signatus, [2 ‥ 5]> b"), "{emitted}");
    assert!(emitted.contains("lista<signatus, [1 … ∞]> c"), "{emitted}");
}

#[test]
fn tensor_length_range_slot_round_trips() {
    let source = "functio f<magnitudo R>(tensor<f32, [R, 1 … ∞]> value) → vacuum {}\n";
    let emitted = assert_idempotent(source);
    assert!(
        emitted.contains("1 … ∞"),
        "range slot was not preserved: {emitted}"
    );
}

#[test]
fn tensor_length_range_slot_round_trips_in_english_and_latin() {
    let latin = assert_idempotent("functio f(tensor<f32, [3, 1 … ∞]> value) → vacuum {}\n");
    assert!(
        latin.contains("1 … ∞"),
        "inclusive range was not preserved: {latin}"
    );
    let half_open = assert_idempotent("functio f(tensor<f32, [3, 1 ‥ 5]> value) → vacuum {}\n");
    assert!(
        half_open.contains("1 ‥ 5"),
        "half-open range was not preserved: {half_open}"
    );

    let pack_path = crate::locale::workspace_locale_pack_path("en");
    let pack = crate::locale::LocalePack::from_toml_path(&pack_path)
        .expect("installed English pack loads");
    let session = Session::new(Config::default().with_latin_locale().with_locale_pack(pack));
    let result = reemit_faber(
        &session,
        session
            .config
            .locale_pack
            .as_ref()
            .expect("emission locale pack"),
        "range-en.fab",
        "fn bounded(tensor<float, [3, 1 ‥ 5]> value) → void {}\n",
    );
    assert!(
        result.success(),
        "English re-emission failed: {:?}",
        result
            .diagnostics
            .iter()
            .map(|diagnostic| diagnostic.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let english = result.output.expect("English emission").code;
    assert!(
        english.contains("1 ‥ 5"),
        "English range was not preserved: {english}"
    );
}

fn english_pack() -> crate::locale::LocalePack {
    crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("English pack loads")
}

const RECORD_REST_SOURCE: &str = "main {\n    let record<loss: f32, steps: int> metrics ← record<loss: f32, steps: int> { loss = 3.0, steps = 4 }\n    let {loss, rest leftover} ← metrics\n    let _ stepsCopy ← leftover.steps\n    let _ leftoverCopy ← leftover\n    from metrics let steps as taken, rest remainder\n    let _ takenCopy ← taken\n    let _ remainderCopy ← remainder\n}\n";

#[test]
fn destructuring_record_rests_pass_authored_type_revalidation() {
    let pack = english_pack();
    let session = Session::new(Config::default().with_resolved_locale_pack(pack.clone()));
    let result = reemit_faber(&session, &pack, "record-rest.fab", RECORD_REST_SOURCE);
    assert!(
        result.success(),
        "record-rest re-emission must pass the type gate: {:?}",
        result
            .diagnostics
            .iter()
            .map(|diagnostic| diagnostic.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let emitted = result.output.expect("record-rest output").code;
    let second = reemit_faber(&session, &pack, "record-rest.fab", &emitted);
    assert!(
        second.success(),
        "record-rest output must re-emit: {:?}",
        second.diagnostics
    );
    assert_eq!(second.output.expect("second output").code, emitted);
}

#[test]
fn an_extra_expression_ascription_beside_a_remainder_still_fails() {
    let pack = english_pack();
    let session = Session::new(Config::default().with_resolved_locale_pack(pack.clone()));
    let prepared =
        prepare_program_module_for_name("record-rest-extra.fab", RECORD_REST_SOURCE, &session)
            .expect("prepare record-rest source");
    let analysis = analyze_source(
        &prepared.session,
        "record-rest-extra.fab",
        RECORD_REST_SOURCE,
        AnalyzeRequest {
            cli_program: None,
            contract: prepared.contract,
        },
    )
    .expect("analyze record-rest source");
    let emitted = reemit_faber(&session, &pack, "record-rest-extra.fab", RECORD_REST_SOURCE)
        .output
        .expect("record-rest output")
        .code;
    let close = emitted.rfind('}').expect("program body closes");
    let mut extra = emitted.clone();
    // The unrelated ascription must reanalyze cleanly: a ranged cell read is a
    // proven fact for `int`, while a runtime sum (`metrics.steps + 1`) is
    // refused as E1392 by the verte-ascription law before the authored-form
    // check runs. So the authored-form count is what refuses the output.
    extra.insert_str(close, "    let _ unrelated ← metrics.steps ∷ int\n");
    let diagnostic = crate::compile::revalidate_emitted_output(
        &session,
        "record-rest-extra.fab",
        &extra,
        &analysis,
        &pack,
    )
    .expect_err("an unrelated expression ascription must still fail");
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(DiagnosticId::AuthoredTypeFormCountDiverged),
        "unexpected diagnostic: {diagnostic:?}"
    );
}

#[test]
fn an_extra_record_initializer_beside_a_remainder_still_fails() {
    let pack = english_pack();
    let session = Session::new(Config::default().with_resolved_locale_pack(pack.clone()));
    let prepared =
        prepare_program_module_for_name("record-rest-extra.fab", RECORD_REST_SOURCE, &session)
            .expect("prepare record-rest source");
    let analysis = analyze_source(
        &prepared.session,
        "record-rest-extra.fab",
        RECORD_REST_SOURCE,
        AnalyzeRequest {
            cli_program: None,
            contract: prepared.contract,
        },
    )
    .expect("analyze record-rest source");
    let mut emitted = reemit_faber(&session, &pack, "record-rest-extra.fab", RECORD_REST_SOURCE)
        .output
        .expect("record-rest output")
        .code;
    let close = emitted.rfind('}').expect("program body closes");
    emitted.insert_str(
        close,
        "    let _ unrelated ← record<steps: int> { steps = 4 }\n",
    );
    let diagnostic = crate::compile::revalidate_emitted_output(
        &session,
        "record-rest-extra.fab",
        &emitted,
        &analysis,
        &pack,
    )
    .expect_err("an unrelated record initializer must still fail");
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(DiagnosticId::AuthoredTypeFormMapDiverged),
        "{diagnostic:?}"
    );
}

#[test]
fn a_remainder_with_the_wrong_record_shape_still_fails() {
    let pack = english_pack();
    let session = Session::new(Config::default().with_resolved_locale_pack(pack.clone()));
    let source = "main {\n    let record<loss: f32, steps: int> metrics ← record<loss: f32, steps: int> { loss = 3.0, steps = 4 }\n    let record<name: string, count: int> tally ← record<name: string, count: int> { name = \"a\", count = 2 }\n    from metrics let loss, rest leftover\n    let _ leftoverCopy ← leftover\n    from tally let name, rest tallyRest\n    let _ tallyRestCopy ← tallyRest\n}\n";
    let prepared = prepare_program_module_for_name("record-rest-shape.fab", source, &session)
        .expect("prepare two remainders");
    let analysis = analyze_source(
        &prepared.session,
        "record-rest-shape.fab",
        source,
        AnalyzeRequest {
            cli_program: None,
            contract: prepared.contract,
        },
    )
    .expect("analyze two remainders");
    let emitted = reemit_faber(&session, &pack, "record-rest-shape.fab", source)
        .output
        .expect("two-remainder output")
        .code;
    let mut lines = emitted.lines().map(str::to_owned).collect::<Vec<_>>();
    let first = lines
        .iter()
        .position(|line| line.contains("leftover") && line.contains('←'))
        .expect("leftover remainder line");
    let second = lines
        .iter()
        .position(|line| line.contains("tallyRest") && line.contains('←'))
        .expect("tally remainder line");
    let split = |line: &str, binding: &str| {
        let (left, right) = line.split_once('←').expect("remainder binding uses ←");
        let prefix = left
            .trim_end()
            .strip_suffix(binding)
            .expect("binding ends the declaration prefix");
        (prefix.to_owned(), right.to_owned())
    };
    let (first_prefix, first_rhs) = split(&lines[first], "leftover");
    let (second_prefix, second_rhs) = split(&lines[second], "tallyRest");
    lines[first] = format!("{second_prefix} leftover←{second_rhs}");
    lines[second] = format!("{first_prefix} tallyRest←{first_rhs}");
    let swapped = format!("{}\n", lines.join("\n"));
    let diagnostic = crate::compile::revalidate_emitted_output(
        &session,
        "record-rest-shape.fab",
        &swapped,
        &analysis,
        &pack,
    )
    .expect_err("remainders swapped between bindings must fail");
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(DiagnosticId::AuthoredTypeFormMapDiverged),
        "unexpected diagnostic: {diagnostic:?}"
    );
}

#[test]
fn objectum_reference_matches_the_format_golden_fixture() {
    let reference_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/keyword/ex/objectum.fab");
    let reference = fs::read_to_string(&reference_path).expect("read objectum reference");
    let split = crate::driver::split_frontmatter(&reference).expect("split objectum reference");
    let pack = english_pack();
    let session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_resolved_locale_pack(pack.clone()),
    );
    let result = reemit_faber(
        &session,
        &pack,
        reference_path.to_str().expect("utf8 path"),
        split.body,
    );
    assert!(
        result.success(),
        "objectum must format: {:?}",
        result
            .diagnostics
            .iter()
            .map(|diagnostic| diagnostic.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let mut body = result.output.expect("objectum output").code;
    if !body.ends_with('\n') {
        body.push('\n');
    }
    let golden_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/format/keyword-ex-objectum.format.expected");
    let golden = fs::read_to_string(&golden_path).expect("read objectum golden");
    let golden_body = crate::driver::split_frontmatter(&golden)
        .expect("split objectum golden")
        .body;
    assert_eq!(
        body, golden_body,
        "reference round trip must match the golden output"
    );
    let fixture = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/format/keyword-ex-objectum.fab"),
    )
    .expect("read objectum fixture");
    assert_eq!(
        fixture, reference,
        "fixture must copy the complete reference"
    );
    let second = reemit_faber(
        &session,
        &pack,
        reference_path.to_str().expect("utf8 path"),
        golden_body,
    );
    assert!(
        second.success(),
        "golden output must re-emit: {:?}",
        second.diagnostics
    );
    assert_eq!(second.output.expect("second output").code, body);
}

/// Canonical trailing-newline treatment, matching what `faber format` writes:
/// no trailing blank lines, exactly one final newline.
fn one_trailing_newline(text: &str) -> String {
    let trimmed = text.trim_end_matches('\n');
    if trimmed.is_empty() {
        String::new()
    } else {
        format!("{trimmed}\n")
    }
}

#[test]
fn format_pins_inferred_pure_accept_fixture() {
    use crate::test_gate::assert_canonical_idempotent;

    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference/modifier/generis");
    for fixture in ["inferred-pure-accept.fab", "inferred-static-accept.fab"] {
        let path = dir.join(fixture);
        let source = fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
        let authored = crate::driver::split_frontmatter(&source)
            .expect("split fixture")
            .body;
        let canonical = assert_canonical_idempotent(&path.display().to_string(), &source)
            .unwrap_or_else(|err| panic!("{fixture}: {err}"));
        assert_eq!(
            one_trailing_newline(&canonical),
            one_trailing_newline(authored),
            "{fixture} format drift"
        );
    }
}

/// Every `corpus/format` fixture re-emits to the body pinned in its
/// `.format.expected` sibling, and that body is a fixed point of the checked
/// re-emission under the fixture's own locale.
///
/// `faber format` writes the pinned bytes, so an emitter change that drifts a
/// pinned form fails here, next to the emitter. The `modifier-*` fixtures pin the
/// canonical `nota` spelling of a Latin `scribe` statement: the meaning
/// fingerprint compares the emitted output operation against the authored one,
/// so a `scribe`/`nota` mismatch refuses the whole fixture and no pin can be
/// produced.
#[test]
fn format_corpus_pins_every_fixture_body() {
    use crate::test_gate::assert_canonical_idempotent;

    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/format");
    let mut fixtures: Vec<PathBuf> = fs::read_dir(&dir)
        .unwrap_or_else(|err| panic!("read {}: {err}", dir.display()))
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("fab"))
        .collect();
    fixtures.sort();
    assert!(
        fixtures.len() >= 12,
        "format corpus shrank to {}",
        fixtures.len()
    );

    let mut failures = Vec::new();
    for fixture in &fixtures {
        let stem = fixture
            .file_stem()
            .and_then(|stem| stem.to_str())
            .expect("utf8 fixture stem");
        let name = fixture.display().to_string();
        let source = fs::read_to_string(fixture).unwrap_or_else(|err| panic!("read {name}: {err}"));
        let expected_path = dir.join(format!("{stem}.format.expected"));
        let expected = fs::read_to_string(&expected_path)
            .unwrap_or_else(|err| panic!("read {}: {err}", expected_path.display()));
        let expected_body = match crate::driver::split_frontmatter(&expected) {
            Ok(split) => split.body,
            Err(err) => {
                failures.push(format!("{stem}: pinned document does not split: {err}"));
                continue;
            }
        };
        let body = match assert_canonical_idempotent(&name, &source) {
            Ok(body) => one_trailing_newline(&body),
            Err(detail) => {
                failures.push(format!("{stem}: {detail}"));
                continue;
            }
        };
        if body != expected_body {
            failures.push(format!(
                "{stem}: canonical body must be byte-identical to the pinned .format.expected body\n===== pinned\n{expected_body}===== canonical\n{body}"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "format corpus failures:\n{}",
        failures.join("\n")
    );
}

#[test]
fn reported_reference_roundtrips() {
    let pack = english_pack();
    let session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_resolved_locale_pack(pack.clone()),
    );
    for path in [
        "concept/reducta-range-en/evaluation-order.fab",
        "concept/range-head-sugar-en/optional-f32-functions.fab",
        "concept/range-head-sugar-en/optional-f32-integer-conversion.fab",
        "concept/range-head-sugar-en/optional-f32-record.fab",
        "concept/range-head-sugar-en/exact-range-reductions.fab",
        "operator-group/range/ranged-witness-caller-direct.fab",
        "operator-group/range/ranged-witness-caller-direct-trap.fab",
        "operator-group/range/ranged-witness-caller-affine.fab",
        "operator-group/range/ranged-witness-caller-affine-trap.fab",
        "operator-group/range/ranged-witness-caller-generic.fab",
        "operator-group/range/ranged-witness-caller-generic-trap.fab",
        "operator-group/range/ranged-witness-caller-type-shadow.fab",
    ] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus/reference")
            .join(path);
        let source = fs::read_to_string(&path).unwrap();
        let body = crate::driver::split_frontmatter(&source).unwrap().body;
        let result = reemit_faber(&session, &pack, path.to_str().unwrap(), body);
        assert!(
            result.success(),
            "{}: {:?}",
            path.display(),
            result.diagnostics
        );
        let output = result.output.unwrap().code;
        let second = reemit_faber(&session, &pack, path.to_str().unwrap(), &output);
        assert!(
            second.success(),
            "second pass {}: {:?}",
            path.display(),
            second.diagnostics
        );
        assert_eq!(output, second.output.unwrap().code, "{}", path.display());
    }
}

/// `ranged-witness-caller-callable.fab` was reported as a format `E0049`. Its
/// callable parameter's range head binds the enclosing `size N` witness, so the
/// regression drives the whole frontmatter-carrying document from its real path,
/// the input the formatter saw, and requires re-analysis plus a byte-stable
/// fixed point with both range-witness spellings intact.
#[test]
fn ranged_witness_callable_argument_formats_the_full_document() {
    use crate::test_gate::assert_canonical_idempotent;

    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/operator-group/range/ranged-witness-caller-callable.fab");
    let source =
        fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
    let name = path.display().to_string();

    // The format gate resolves the `locale = "en"` frontmatter itself, re-emits
    // the frontmatter-carrying document, and requires a byte-identical second pass.
    let canonical = assert_canonical_idempotent(&name, &source)
        .unwrap_or_else(|err| panic!("{}: {err}", path.display()));
    assert!(
        canonical.contains("(trapping<i32, 0 ‥ N>) → i32 check"),
        "callable range witness was not preserved:\n{canonical}"
    );
    assert!(
        canonical.contains("fn (trapping<i32, 0 ‥ N> x) ∴ x"),
        "range witness closure was not preserved:\n{canonical}"
    );

    // The same document through the explicit English reader must re-analyze and
    // re-emit to a fixed point as well, without the frontmatter peel.
    let pack = english_pack();
    let session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_resolved_locale_pack(pack.clone()),
    );
    let result = reemit_faber(&session, &pack, &name, &source);
    assert!(
        result.success(),
        "{}: {:?}",
        path.display(),
        result.diagnostics
    );
    let output = result.output.unwrap().code;
    let second = reemit_faber(&session, &pack, &name, &output);
    assert!(
        second.success(),
        "second pass {}: {:?}",
        path.display(),
        second.diagnostics
    );
    assert_eq!(output, second.output.unwrap().code, "{}", path.display());
}

/// The reported `format` failures that were neither `E0049` nor `E0046` (`E0002`,
/// `E0877` and `E0925`): each whole document has to format from its real path to a
/// byte-stable fixed point with its authored optional or reduction spelling intact.
#[test]
fn format_other_reported_reference_documents_reach_a_fixed_point() {
    use crate::test_gate::assert_canonical_idempotent;

    for (relative, retained) in [
        (
            "concept/range-head-sugar-en/optional-nested-direct-shared.fab",
            "let Outer outer ← held coalesce fallback\n",
        ),
        (
            "concept/reducta-range-optional-en/reducta-range-optional-en.fab",
            "return reduce via min from n ‥ 3 let k ∴ 10 - k\n",
        ),
        (
            "concept/range-head-sugar-en/invalid-carried-aligned-length.fab",
            "reduce exclusive bound(9) step 2 with exclusive bound(2) carry 1 as acc let i with j {\n",
        ),
    ] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus/reference")
            .join(relative);
        let source = fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
        let canonical = assert_canonical_idempotent(&path.display().to_string(), &source)
            .unwrap_or_else(|err| panic!("{}: {err}", path.display()));
        assert!(
            canonical.contains(retained),
            "{}: authored spelling not retained:\n{canonical}",
            path.display()
        );
    }
}

#[test]
fn range_witness_and_reduction_convert_and_return() {
    let en = english_pack();
    for locale in ["la", "th-TH"] {
        let target = crate::locale::LocalePack::from_toml_path(
            crate::locale::workspace_locale_pack_path(locale),
        )
        .unwrap();
        let source_session = Session::new(
            Config::default()
                .with_target(Target::HirFaber)
                .with_resolved_locale_pack(en.clone()),
        );
        let target_session = Session::new(
            Config::default()
                .with_target(Target::HirFaber)
                .with_resolved_locale_pack(target.clone()),
        );
        for path in [
            "concept/range-head-sugar-en/exact-range-reductions.fab",
            "operator-group/range/ranged-witness-caller-affine.fab",
        ] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../corpus/reference")
                .join(path);
            let source = fs::read_to_string(&path).unwrap();
            let body = crate::driver::split_frontmatter(&source).unwrap().body;
            let out = reemit_faber(&source_session, &target, path.to_str().unwrap(), body);
            assert!(
                out.success(),
                "{locale} {}: {:?}",
                path.display(),
                out.diagnostics
            );
            let back = reemit_faber(
                &target_session,
                &en,
                path.to_str().unwrap(),
                &out.output.unwrap().code,
            );
            assert!(
                back.success(),
                "{locale} {}: {:?}",
                path.display(),
                back.diagnostics
            );
        }
    }
}

#[test]
fn conversion_comparisons_and_arithmetic_reemit() {
    let pack = english_pack();
    let session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_resolved_locale_pack(pack.clone()),
    );
    let source = "main {
let signed n ← 2
print n ↦ f64 ≡ 2.0
let f64 total ← (n ↦ f64) + 1.0
print total
}";
    let result = reemit_faber(&session, &pack, "conversion-precedence.fab", source);
    assert!(result.success(), "{:?}", result.diagnostics);
    let output = result.output.unwrap().code;
    assert!(output.contains("n ↦ f64 ≡ 2.0"), "{output}");
    assert!(output.contains("(n ↦ f64) + 1.0"), "{output}");
    let again = reemit_faber(&session, &pack, "conversion-precedence.fab", &output);
    assert!(again.success(), "{:?}", again.diagnostics);
}

#[test]
fn function_type_children_preserve_aliases_across_locales() {
    let en = english_pack();
    let source = "type Op = (signed) → signed ∪ none\ntype Factory = (Op) → Op ∪ none\nmain {}\n";
    for locale in ["la", "ar", "th-TH"] {
        let target = crate::locale::LocalePack::from_toml_path(
            crate::locale::workspace_locale_pack_path(locale),
        )
        .unwrap();
        let en_session = Session::new(
            Config::default()
                .with_target(Target::HirFaber)
                .with_resolved_locale_pack(en.clone()),
        );
        let target_session = Session::new(
            Config::default()
                .with_target(Target::HirFaber)
                .with_resolved_locale_pack(target.clone()),
        );
        let out = reemit_faber(&en_session, &target, "function-alias.fab", source);
        assert!(out.success(), "{locale}: {:?}", out.diagnostics);
        let emitted = out.output.unwrap().code;
        assert!(emitted.contains("(Op) → Op ∪"), "{locale}: {emitted}");
        let back = reemit_faber(&target_session, &en, "function-alias.fab", &emitted);
        assert!(back.success(), "{locale}: {:?}", back.diagnostics);
        assert!(back.output.unwrap().code.contains("(Op) → Op ∪ none"));
    }
}

#[test]
fn ranged_integer_width_converts_to_non_latin_locales() {
    let en = english_pack();
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/keyword/itera/apud-proven-index.fab");
    let source = fs::read_to_string(&path).unwrap();
    let body = crate::driver::split_frontmatter(&source).unwrap().body;
    let source_session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_resolved_locale_pack(en.clone()),
    );
    for locale in ["ar", "hi", "th-TH", "vi", "zh-Hans", "zh-Hant"] {
        let target = crate::locale::LocalePack::from_toml_path(
            crate::locale::workspace_locale_pack_path(locale),
        )
        .unwrap();
        let target_session = Session::new(
            Config::default()
                .with_target(Target::HirFaber)
                .with_resolved_locale_pack(target.clone()),
        );
        let out = reemit_faber(&source_session, &target, path.to_str().unwrap(), body);
        assert!(out.success(), "{locale}: {:?}", out.diagnostics);
        let back = reemit_faber(
            &target_session,
            &en,
            path.to_str().unwrap(),
            &out.output.unwrap().code,
        );
        assert!(back.success(), "{locale}: {:?}", back.diagnostics);
    }
}

#[test]
fn bits_param_converts_and_returns() {
    let en = english_pack();
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/concept/bits-param/bits-param.fab");
    let source = fs::read_to_string(&path).unwrap();
    let body = crate::driver::split_frontmatter(&source).unwrap().body;
    for locale in ["ar", "hi", "th-TH", "vi", "zh-Hans", "zh-Hant"] {
        let target = crate::locale::LocalePack::from_toml_path(
            crate::locale::workspace_locale_pack_path(locale),
        )
        .unwrap();
        let en_session = Session::new(
            Config::default()
                .with_target(Target::HirFaber)
                .with_resolved_locale_pack(en.clone()),
        );
        let target_session = Session::new(
            Config::default()
                .with_target(Target::HirFaber)
                .with_resolved_locale_pack(target.clone()),
        );
        let out = reemit_faber(&en_session, &target, path.to_str().unwrap(), body);
        assert!(out.success(), "{locale} outbound: {:?}", out.diagnostics);
        let back = reemit_faber(
            &target_session,
            &en,
            path.to_str().unwrap(),
            &out.output.unwrap().code,
        );
        assert!(back.success(), "{locale} return: {:?}", back.diagnostics);
    }
}

#[test]
fn thai_cli_reference_converts_and_returns() {
    let en = english_pack();
    let thai = crate::locale::LocalePack::from_toml_path(
        crate::locale::workspace_locale_pack_path("th-TH"),
    )
    .unwrap();
    let en_session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_resolved_locale_pack(en.clone()),
    );
    let thai_session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_resolved_locale_pack(thai.clone()),
    );
    for path in [
        "annotation/cli/cli.fab",
        "annotation/cli/cli-braced.fab",
        "annotation/optio/optio-braced.fab",
        "keyword/operandus/operandus.fab",
        "keyword/optio/optio.fab",
        "keyword/ubique/ubique.fab",
    ] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus/reference")
            .join(path);
        let source = fs::read_to_string(&path).unwrap();
        let body = crate::driver::split_frontmatter(&source).unwrap().body;
        let out = reemit_faber(&en_session, &thai, path.to_str().unwrap(), body);
        assert!(
            out.success(),
            "{} outbound: {:?}",
            path.display(),
            out.diagnostics
        );
        let back = reemit_faber(
            &thai_session,
            &en,
            path.to_str().unwrap(),
            &out.output.unwrap().code,
        );
        assert!(
            back.success(),
            "{} return: {:?}",
            path.display(),
            back.diagnostics
        );
    }
}

#[test]
fn python_target_import_reemits_with_required_bindings() {
    let pack = english_pack();
    let session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_resolved_locale_pack(pack.clone()),
    );
    for path in [
        "concept/python-import-forced/python-import-forced.fab",
        "concept/python-import-nullable/python-import-nullable.fab",
    ] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus/reference")
            .join(path);
        let source = fs::read_to_string(&path).unwrap();
        let body = crate::driver::split_frontmatter(&source).unwrap().body;
        let result = reemit_faber(&session, &pack, path.to_str().unwrap(), body);
        assert!(
            result.success(),
            "{}: {:?}",
            path.display(),
            result.diagnostics
        );
        let emitted = result.output.unwrap().code;
        let again = reemit_faber(&session, &pack, path.to_str().unwrap(), &emitted);
        assert!(
            again.success(),
            "{}: {:?}",
            path.display(),
            again.diagnostics
        );
        assert_eq!(emitted, again.output.unwrap().code);
    }
}

#[test]
fn associated_size_reference_formats() {
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
            .unwrap();
    let session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_resolved_locale_pack(pack.clone()),
    );
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/keyword/implet/associated-size.fab");
    let source = fs::read_to_string(&path).unwrap();
    let body = crate::driver::split_frontmatter(&source).unwrap().body;
    let out = reemit_faber(&session, &pack, path.to_str().unwrap(), body);
    assert!(out.success(), "{:?}", out.diagnostics);
    let emitted = out.output.unwrap().code;
    assert!(emitted.contains("fixum magnitudo N = 4"), "{emitted}");
    let again = reemit_faber(&session, &pack, path.to_str().unwrap(), &emitted);
    assert!(again.success(), "{:?}", again.diagnostics);
    assert_eq!(emitted, again.output.unwrap().code);
    let en = english_pack();
    let en_session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_resolved_locale_pack(en.clone()),
    );
    let converted = reemit_faber(&session, &en, path.to_str().unwrap(), body);
    assert!(converted.success(), "{:?}", converted.diagnostics);
    let output = converted.output.unwrap().code;
    assert!(output.contains("const size N = 4"), "{output}");
    let back = reemit_faber(&en_session, &pack, path.to_str().unwrap(), &output);
    assert!(back.success(), "{:?}", back.diagnostics);
}

#[test]
fn associated_size_forwarding_preserves_const_fields() {
    let pack = english_pack();
    let session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_resolved_locale_pack(pack.clone()),
    );
    let body = "class P<size M> { const size N = M\n const signed K = 4 }";
    let result = reemit_faber(&session, &pack, "size-forward.fab", body);
    assert!(result.success(), "{:?}", result.diagnostics);
    let emitted = result.output.unwrap().code;
    assert!(emitted.contains("const size N = M"), "{emitted}");
    assert!(emitted.contains("const signed K = 4"), "{emitted}");
    let again = reemit_faber(&session, &pack, "size-forward.fab", &emitted);
    assert!(again.success(), "{:?}", again.diagnostics);
    assert_eq!(emitted, again.output.unwrap().code);
}

#[test]
fn policy_param_reference_reemits() {
    let en = english_pack();
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/concept/policy-param/policy-param.fab");
    let source = fs::read_to_string(&path).unwrap();
    let body = crate::driver::split_frontmatter(&source).unwrap().body;
    let session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_resolved_locale_pack(en.clone()),
    );
    let out = reemit_faber(&session, &en, path.to_str().unwrap(), body);
    assert!(out.success(), "{:?}", out.diagnostics);
    let emitted = out.output.unwrap().code;
    assert!(emitted.contains("[sum, max] = sum"), "{emitted}");
    let again = reemit_faber(&session, &en, path.to_str().unwrap(), &emitted);
    assert!(again.success(), "{:?}", again.diagnostics);
    assert_eq!(emitted, again.output.unwrap().code);
    for locale in ["la", "ar", "hi", "th-TH", "vi", "zh-Hans", "zh-Hant"] {
        let target = crate::locale::LocalePack::from_toml_path(
            crate::locale::workspace_locale_pack_path(locale),
        )
        .unwrap();
        let converted = reemit_faber(&session, &target, path.to_str().unwrap(), body);
        assert!(converted.success(), "{locale}: {:?}", converted.diagnostics);
        let output = converted.output.unwrap().code;
        let target_session = Session::new(
            Config::default()
                .with_target(Target::HirFaber)
                .with_resolved_locale_pack(target),
        );
        let back = reemit_faber(&target_session, &en, path.to_str().unwrap(), &output);
        assert!(back.success(), "{locale}: {:?}\n{output}", back.diagnostics);
        let back = back.output.unwrap().code;
        assert!(back.contains("tag<via sum>(1)"), "{locale}: {back}");
        assert!(back.contains("forward<via max>(2)"), "{locale}: {back}");
    }
}

#[test]
fn named_policy_member_is_not_localized() {
    let en = english_pack();
    let la =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
            .unwrap();
    let session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_resolved_locale_pack(en.clone()),
    );
    let source = "enum Strategy { summa, other }\nfn tag<via V ∈ Strategy>(signed x) → signed { return x }\nmain { let signed x ← tag<via summa>(1) }";
    let out = reemit_faber(&session, &la, "named-policy.fab", source);
    assert!(out.success(), "{:?}", out.diagnostics);
    let latin = out.output.unwrap().code;
    assert!(latin.contains("tag<via summa>(1)"), "{latin}");
    let la_session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_resolved_locale_pack(la),
    );
    let back = reemit_faber(&la_session, &en, "named-policy.fab", &latin);
    assert!(back.success(), "{:?}\n{latin}", back.diagnostics);
    assert!(back.output.unwrap().code.contains("tag<via summa>(1)"));
    let invalid =
        "fn tag<via V>(signed x) → signed { return x }\nmain { let signed x ← tag<via summa>(1) }";
    let refused = reemit_faber(&session, &en, "foreign-policy.fab", invalid);
    assert!(
        !refused.success(),
        "foreign policy spelling must remain invalid"
    );
    assert!(
        refused
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E1146")),
        "{:?}",
        refused.diagnostics
    );
}

#[test]
fn carried_range_lockstep_formats_and_converts() {
    for (locale, path) in [
        (
            "en",
            "concept/reducta-carry-range-lockstep-en/reducta-carry-range-lockstep-en.fab",
        ),
        (
            "la",
            "concept/reducta-carry-range-lockstep-la/reducta-carry-range-lockstep-la.fab",
        ),
    ] {
        let pack = crate::locale::LocalePack::from_toml_path(
            crate::locale::workspace_locale_pack_path(locale),
        )
        .unwrap();
        let session = Session::new(
            Config::default()
                .with_target(Target::HirFaber)
                .with_resolved_locale_pack(pack.clone()),
        );
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus/reference")
            .join(path);
        let source = fs::read_to_string(&path).unwrap();
        let body = crate::driver::split_frontmatter(&source).unwrap().body;
        let out = reemit_faber(&session, &pack, path.to_str().unwrap(), body);
        assert!(out.success(), "{locale}: {:?}", out.diagnostics);
        let emitted = out.output.unwrap().code;
        let again = reemit_faber(&session, &pack, path.to_str().unwrap(), &emitted);
        assert!(again.success(), "{locale}: {:?}", again.diagnostics);
        assert_eq!(emitted, again.output.unwrap().code);
        let other = if locale == "en" { "la" } else { "en" };
        let target = crate::locale::LocalePack::from_toml_path(
            crate::locale::workspace_locale_pack_path(other),
        )
        .unwrap();
        let target_session = Session::new(
            Config::default()
                .with_target(Target::HirFaber)
                .with_resolved_locale_pack(target.clone()),
        );
        let converted = reemit_faber(&session, &target, path.to_str().unwrap(), body);
        assert!(
            converted.success(),
            "{locale} to {other}: {:?}",
            converted.diagnostics
        );
        let back = reemit_faber(
            &target_session,
            &pack,
            path.to_str().unwrap(),
            &converted.output.unwrap().code,
        );
        assert!(
            back.success(),
            "{other} to {locale}: {:?}",
            back.diagnostics
        );
    }
}

#[test]
fn ledger_and_ascii_methods_format_and_convert() {
    let en = english_pack();
    let session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_resolved_locale_pack(en.clone()),
    );
    for path in [
        "keyword/tabulae/tabulae.fab",
        "type/ascii/bare-ascii-methods.fab",
    ] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus/reference")
            .join(path);
        let source = fs::read_to_string(&path).unwrap();
        let body = crate::driver::split_frontmatter(&source).unwrap().body;
        for locale in ["en", "la", "th-TH"] {
            let target = crate::locale::LocalePack::from_toml_path(
                crate::locale::workspace_locale_pack_path(locale),
            )
            .unwrap();
            let target_session = Session::new(
                Config::default()
                    .with_target(Target::HirFaber)
                    .with_resolved_locale_pack(target.clone()),
            );
            let out = reemit_faber(&session, &target, path.to_str().unwrap(), body);
            assert!(
                out.success(),
                "{} {locale}: {:?}",
                path.display(),
                out.diagnostics
            );
            let back = reemit_faber(
                &target_session,
                &en,
                path.to_str().unwrap(),
                &out.output.unwrap().code,
            );
            assert!(
                back.success(),
                "{} {locale} return: {:?}",
                path.display(),
                back.diagnostics
            );
        }
    }
}

#[test]
fn answer_head_and_external_roundtrip_in_en_and_la() {
    let en = english_pack();
    let la =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
            .expect("la pack loads");
    let aliases = std::collections::BTreeMap::from([("app".to_owned(), "@demo/app".to_owned())]);
    let en_session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_resolved_locale_pack(en.clone())
            .with_route_aliases(aliases.clone()),
    );
    let la_session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_resolved_locale_pack(la.clone())
            .with_route_aliases(aliases),
    );
    let source = "\
answer 'app:ping' () → string {
    return \"pong\"
}

answer 'app:host' (string msg) external → string ⇥ string

@ answer 'app:legacy'
fn legacy() → string {
    return \"ok\"
}
";
    let en_out = reemit_faber(&en_session, &en, "answer_head.fab", source);
    assert!(en_out.success(), "en emit: {:?}", en_out.diagnostics);
    let en_code = en_out.output.expect("en code").code;
    assert!(
        en_code.contains("answer 'app:ping' () → string {"),
        "{en_code}"
    );
    assert!(
        en_code.contains("answer 'app:host' (string msg) external → string ⇥ string"),
        "{en_code}"
    );
    assert!(en_code.contains("@ answer 'app:legacy'"), "{en_code}");
    assert!(
        !en_code.contains("__answer_"),
        "synthetic name leaked:\n{en_code}"
    );

    let en_second = reemit_faber(&en_session, &en, "answer_head.fab", &en_code);
    assert!(
        en_second.success(),
        "en idempotent: {:?}",
        en_second.diagnostics
    );
    assert_eq!(en_code, en_second.output.expect("en second").code);

    let la_out = reemit_faber(&en_session, &la, "answer_head.fab", source);
    assert!(la_out.success(), "la emit: {:?}", la_out.diagnostics);
    let la_code = la_out.output.expect("la code").code;
    assert!(
        la_code.contains("responsum 'app:ping' () → textus {"),
        "{la_code}"
    );
    assert!(
        la_code.contains("responsum 'app:host' (textus msg) externa → textus ⇥ textus"),
        "{la_code}"
    );
    assert!(la_code.contains("@ ad 'app:legacy'"), "{la_code}");

    let back_to_en = reemit_faber(&la_session, &en, "answer_head.fab", &la_code);
    assert!(back_to_en.success(), "la->en: {:?}", back_to_en.diagnostics);
    assert_eq!(en_code, back_to_en.output.expect("back to en").code);
}
