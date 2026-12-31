//! Pack-template placeholder completeness.
//!
//! One diagnostic whose pack template names a placeholder its emit site does
//! not supply used to abort the whole run. The renderer now falls back to the
//! base message, but the pack and the emit site must still agree: every
//! required `{name}` in a checked message/help row is either a keyword/type
//! binding of the same pack or an arg the emit sites of that code supply.
//!
//! `SUPPLIED` lists the `DiagnosticId`s whose emit sites pass a fixed arg list;
//! it was read off the emit sites named beside each entry. `FunctionBodyAbsent`
//! is not read from that table: its args come from parsing a real bodyless
//! function, so a pack or emit-site drift fails here.

use radix_diagnostics::{DIAGNOSTIC_CODES, Diagnostic, DiagnosticId, DiagnosticPhase};
use radix_semantic::PassConfig;
use radix_semantic::locale::{LocalePack, installed_locale_registry};
use std::collections::BTreeSet;
use std::path::PathBuf;

fn analyze_source_with_config(source: &str, config: PassConfig) -> radix_semantic::SemanticResult {
    let pack = config
        .locale_pack
        .as_ref()
        .expect("analyze_source_with_config requires config.locale_pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(
        source,
        pack as &dyn radix_lexer::KeywordPack,
    ));
    let program = parsed.program.expect("fixture must parse");
    radix_semantic::analyze(&program, &config, &mut parsed.interner)
}

fn analyze_source_la(source: &str) -> radix_semantic::SemanticResult {
    let mut config = PassConfig::base();
    config.locale_pack = Some(radix_semantic::locale::latin_locale_pack());
    analyze_source_with_config(source, config)
}

/// Args supplied by the emit sites of a `DiagnosticId`, beyond keyword/type bindings.
const SUPPLIED: &[(DiagnosticId, &[&str])] = &[
    // radix-semantic typecheck/access.rs: tuple projection bounds.
    (
        DiagnosticId::TupleIndexOutOfBounds,
        &["index", "arity", "max_index"],
    ),
    // radix-module driver/faber_format/collision.rs: target-locale keyword collision during convert.
    (
        DiagnosticId::ConvertTargetLocaleKeywordCollision,
        &["identifier", "locale"],
    ),
    // radix-semantic passes/complexity.rs: an over-budget function reports its
    // name, measured score, the applicable budget, and the ranked per-category
    // `top` attribution; a kernel finding adds `kernel=true` (optional, so
    // packs may ignore it).
    (
        DiagnosticId::ComplexityBudgetExceeded,
        &["function", "score", "budget", "top"],
    ),
    // radix-semantic typecheck/control.rs: a dead union type-test member reports
    // the rendered tested type and union display.
    (DiagnosticId::WarnTypeTestMemberAbsent, &["type", "union"]),
    (
        DiagnosticId::WarnTypeTestMemberAbsent023,
        &["type", "union"],
    ),
    // radix-semantic typecheck/call.rs: union access/member lookup warnings
    // report the union head, and shadowed-method warnings also report method.
    (DiagnosticId::WarnUnionNoCommonMembers, &["union"]),
    (DiagnosticId::WarnUnionNoCommonMembers025, &["union"]),
    (
        DiagnosticId::WarnUnionMethodSignatureShadowed,
        &["method", "union"],
    ),
    (
        DiagnosticId::WarnUnionMethodSignatureShadowed026,
        &["method", "union"],
    ),
    // radix-semantic visibility_annotation.rs and passes/leading_underscore.rs
    // report the authored annotation/name for their style warnings.
    (DiagnosticId::RedundantMemberPublic, &["annotation"]),
    (DiagnosticId::LeadingUnderscore, &["name"]),
    // radix-semantic typecheck/closing.rs: the owner and field in the cycle.
    (DiagnosticId::ClosableInCycle, &["type", "field"]),
    // radix-semantic kernel_legality.rs: the positional lane parameter and kernel.
    (
        DiagnosticId::WarnPositionalLaneParam,
        &["parameter", "kernel"],
    ),
    (
        DiagnosticId::WarnPositionalLaneParam032,
        &["parameter", "kernel"],
    ),
    // radix-parser stmt.rs: missing_block_error
    (DiagnosticId::BlockAbsent, &["block", "ergo"]),
    // radix-parser pattern.rs: PatternInvalid
    (DiagnosticId::PatternInvalid, &["wildcard", "identifier"]),
    // radix-semantic passes/resolve.rs: break/continue/return outside context
    (DiagnosticId::BreakOutsideBreakable, &["keyword", "context"]),
    (DiagnosticId::ContinueOutsideLoop, &["keyword", "context"]),
    (DiagnosticId::ReturnOutsideFunction, &["keyword", "context"]),
    // radix-module diagnostics/convert.rs: convert_from_locale_suggestion
    (
        DiagnosticId::LocaleKeywordSuggestion,
        &["pack", "spelling", "suggestion"],
    ),
    // radix-module driver/mod.rs and faber commands/format.rs: locale load diagnostics
    (DiagnosticId::InvalidId, &["locale_id"]),
    (DiagnosticId::LoadFailed, &["locale_id", "detail"]),
    (DiagnosticId::NoRoot, &["locale_id"]),
    (DiagnosticId::NotAString, &["locale_id"]),
    (DiagnosticId::OutsideRoot, &["locale_id"]),
    (DiagnosticId::Unresolved, &["locale_id"]),
    // radix-semantic passes/typecheck/stmt.rs: reject_read_only_share_into_var
    (DiagnosticId::ConstSharedIntoVar, &["binding", "name"]),
    // radix-semantic passes/typecheck/duplicability.rs: nonduplicable-member refusal
    (DiagnosticId::CopyNonduplicableMember, &["head", "path"]),
    // Borrow analysis reports the named root for bounded-value refusals.
    (DiagnosticId::BoundedBufferCapture, &["name"]),
    (DiagnosticId::BoundedBufferNamedPlace, &["name"]),
    (DiagnosticId::ExplicitValueNeedsMarker, &["name"]),
    // radix-module diagnostics/convert.rs: convert_from_mixed_script_advisory
    (
        DiagnosticId::MixedScriptIdentifier,
        &["identifier", "scripts"],
    ),
    // radix-module diagnostics/convert.rs & radix-semantic locale.rs: deprecated spelling diagnostic
    (
        DiagnosticId::LocaleSpellingDeprecated,
        &["kind", "alias", "replacement"],
    ),
    // radix-semantic: deprecated API use & deprecated @ radix annotation root
    (DiagnosticId::DeprecatedApiUse, &["kind", "name"]),
    (
        DiagnosticId::RadixAnnotationDeprecated,
        &["replacement", "retired"],
    ),
    // faber package/device/split_advice.rs: kernel name and advised device
    (
        DiagnosticId::KernelSerializedOnDevice,
        &["kernel", "device"],
    ),
    // faber engine_route.rs: engine refusal details
    (DiagnosticId::EngineRefused, &["detail"]),
    (DiagnosticId::EngineRefused002, &["kernel", "detail"]),
    // radix-semantic lower/expr.rs: lower_template_application
    (DiagnosticId::MixedPlainNumberedTemplateHoles, &["reads"]),
    // kernel_requirements::performance_warnings supplies the narrowed and natural widths.
    (
        DiagnosticId::NarrowingAnnotationGuard,
        &["width", "natural"],
    ),
    // batch_sync::read supplies the read binding and the kernel whose launch it synchronizes.
    (DiagnosticId::WarnBatchHostSync, &["tensor", "kernel"]),
    (DiagnosticId::WarnBatchHostSync038, &["tensor", "kernel"]),
    // radix-lexer scan.rs: rejected Unicode BiDi control reports escaped codepoint `U+XXXX`.
    (DiagnosticId::BidiControlCharacter, &["char"]),
    // radix-semantic passes/confusable_ident.rs: colliding same-scope spellings.
    (
        DiagnosticId::ConfusableIdentifier,
        &["identifier", "existing"],
    ),
    (DiagnosticId::BareNumericFamilyTypeParam, &["name"]),
    (DiagnosticId::LargeHeaderComment, &["lines", "budget"]),
    (DiagnosticId::LicenseComment, &[]),
    // radix-semantic passes/unit_step_loop.rs: the counter and the reader-locale
    // bounded-loop rewrite.
    (
        DiagnosticId::UnitStepUnboundedLoop,
        &["counter", "suggestion"],
    ),
    // radix-semantic passes/prefer_membership.rs: the operator and suggestion.
    (DiagnosticId::PreferMembership, &["operator", "suggestion"]),
    // radix-semantic typecheck/intrinsics.rs: check_permute_axis_correspondence
    // supplies the shared moving extent for static-extent E1914; size-identity
    // ambiguity omits the optional `{extent}` fragment.
    (
        DiagnosticId::TensorPermuteDuplicateExtentAmbiguous,
        &["extent"],
    ),
    // radix-semantic kernel_legality_body.rs: check_type reports the refused
    // value family and its site; a bare or symbolic-width `signed`/`unsigned`/
    // `decimal` adds the suggested fixed width, and the unsized `int` its site.
    (
        DiagnosticId::KernelNumericWidthRequired,
        &["family", "width", "site"],
    ),
    (DiagnosticId::KernelHostType, &["family", "site"]),
    (DiagnosticId::KernelIntNotAllowed, &["site"]),
    // radix-module program/interface_snapshot.rs: interface_error always names
    // the exported declaration and the structured failure; a failed callable
    // signature adds the offending member, parameter, and type when identified,
    // and a failed struct field default adds `member` and the `field_default`
    // presence marker. The argument is `parameter` (not `param`), which the
    // packs bind as a keyword.
    (
        DiagnosticId::InterfaceExportUnrepresentable,
        &[
            "export",
            "member",
            "parameter",
            "type",
            "field_default",
            "reason",
        ],
    ),
    // faber-device-runtime/src/device/split_advice.rs: KIR loop-fault and vectorize advisories
    (
        DiagnosticId::SurvivingLoopFault,
        &["kernel", "kind", "device", "partitions"],
    ),
    (
        DiagnosticId::DeclinedUnitStrideVectorization,
        &["kernel", "buffer", "device", "partitions", "reason"],
    ),
];

/// Known mismatches that are not fixable inside this unit's write scope.
/// Each must remain a gap: when the emit site is fixed the entry must go.
const KNOWN_GAPS: &[(DiagnosticId, &str)] = &[];

/// Codes whose row only the `la` and `en` packs own.
const ROW_IN_LA_AND_EN_ONLY: &[DiagnosticId] = &[
    DiagnosticId::InvalidId,
    DiagnosticId::LoadFailed,
    DiagnosticId::NoRoot,
    DiagnosticId::NotAString,
    DiagnosticId::OutsideRoot,
    DiagnosticId::Unresolved,
    DiagnosticId::LocaleSpellingDeprecated,
    DiagnosticId::DeprecatedApiUse,
    DiagnosticId::RadixAnnotationDeprecated,
    DiagnosticId::KernelSerializedOnDevice,
    DiagnosticId::SurvivingLoopFault,
    DiagnosticId::DeclinedUnitStrideVectorization,
    DiagnosticId::EngineRefused,
    DiagnosticId::EngineRefused002,
    DiagnosticId::BoundedBufferCapture,
    DiagnosticId::BoundedBufferNamedPlace,
    DiagnosticId::ExplicitValueNeedsMarker,
    DiagnosticId::PreferMembership,
    DiagnosticId::StaticFactLostConversion,
    DiagnosticId::StaticFactDegradedLocal,
];

fn load_pack(locale: &str) -> LocalePack {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../locale")
        .join(locale)
        .join("pack.toml");
    LocalePack::from_toml_path(path).expect("validated reference pack")
}

/// The elementary-math surface — the ten landed names and the five that
/// complete it (operator ruling 2026-10-31) — keeps the standard spelling in
/// every installed pack: no invented Latin, no translation. A pack either
/// carries an identity row (`canonical == key`, identity aliases only) or,
/// like the Latin scaffold, carries no row at all and passes the canonical
/// spelling through unchanged.
#[test]
fn elementary_math_names_keep_the_standard_spelling_in_every_pack() {
    const NAMES: &[&str] = &[
        "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "exp2",
        "log2", "expm1", "log1p", "hypot",
    ];
    for locale in installed_locale_registry().all_ids() {
        let pack = load_pack(locale);
        for name in NAMES {
            let Some(binding) = pack.intrinsics.get(*name) else {
                // No row: the canonical spelling passes through unchanged.
                continue;
            };
            assert_eq!(
                binding.canonical, *name,
                "{locale} translates the elementary math name `{name}`"
            );
            assert!(
                binding.aliases.iter().all(|alias| alias == name),
                "{locale} aliases the elementary math name `{name}`: {:?}",
                binding.aliases
            );
        }
    }
}

#[test]
fn reduction_identity_issue_renders_specific_english_message() {
    let pack = load_pack("en");
    let diagnostic = Diagnostic::from_id_bridged(DiagnosticId::ReductionIdentityNotApplicable);
    let rendered = pack
        .render_diagnostic_text(&diagnostic)
        .expect("render identity diagnostic")
        .expect("flat row");
    println!(
        "{}\n{}",
        rendered.message,
        rendered.help.as_deref().unwrap_or("")
    );
    assert!(rendered.message.contains("identity") && rendered.message.contains("coalesce"));
    assert!(!rendered.message.contains("locale pack missing row"));
    assert!(rendered.help.as_deref().unwrap().contains("coalesce"));
}

/// A kernel naming bare `signed`/`unsigned`/`decimal` is refused for its
/// missing concrete width (`E1916`, with the suggested fixed width), never
/// under the host-heap wording that `inf` and the heap families keep
/// (`E0679`).
#[test]
fn bare_numeric_kernel_family_renders_width_guidance_not_host_heap() {
    assert_eq!(DiagnosticId::KernelNumericWidthRequired.code(), "E1916");
    let english = load_pack("en");
    let bare = english
        .render_diagnostic_text(
            &Diagnostic::from_id_bridged(DiagnosticId::KernelNumericWidthRequired)
                .with_arg("family", "signed")
                .with_arg("width", "i64")
                .with_arg("site", "local"),
        )
        .expect("render bare numeric width diagnostic")
        .expect("E1916 row");
    assert_eq!(
        bare.message,
        "a kernel cannot use `signed` (local); a kernel needs a concrete numeric width"
    );
    assert_eq!(
        bare.help.as_deref(),
        Some("write a fixed width such as `i64`")
    );
    let inf = english
        .render_diagnostic_text(
            &Diagnostic::from_id_bridged(DiagnosticId::KernelHostType)
                .with_arg("family", "inf")
                .with_arg("site", "local"),
        )
        .expect("render host-type diagnostic")
        .expect("E0679 row");
    assert!(inf.message.contains("host heap"));
    assert_ne!(inf.message, bare.message);

    let latin = load_pack("la");
    let bare = latin
        .render_diagnostic_text(
            &Diagnostic::from_id_bridged(DiagnosticId::KernelNumericWidthRequired)
                .with_arg("family", "unsigned")
                .with_arg("width", "u64")
                .with_arg("site", "parameter"),
        )
        .expect("render bare numeric width diagnostic")
        .expect("E1916 row");
    assert!(
        bare.message.contains("`unsigned` (parameter)")
            && bare
                .help
                .as_deref()
                .is_some_and(|help| help.contains("`u64`")),
        "{}",
        bare.message
    );
    let inf = latin
        .render_diagnostic_text(
            &Diagnostic::from_id_bridged(DiagnosticId::KernelHostType)
                .with_arg("family", "inf")
                .with_arg("site", "parameter"),
        )
        .expect("render host-type diagnostic")
        .expect("E0679 row");
    assert_ne!(inf.message, bare.message);
    assert_ne!(inf.help, bare.help);
}

/// E1754 names the exported declaration and, when the emission identified the
/// offending signature piece, the member/parameter/type facts. Field-default
/// refusals add `member` and the `field_default` presence marker so the message
/// and help identify the initializer without rendering raw `reason`. Rendering
/// must include those fragments in both contract packs and stay grammatical
/// when a fact is absent (for example a return-type refusal has no `parameter`).
#[test]
fn interface_export_unrepresentable_renders_identified_facts_in_both_packs() {
    let cases = [
        (
            "en",
            "`close_sandbox`",
            "(parameter `box`)",
            "(type `mut Sandbox`)",
            "(type `string[8]`)",
            "(member `width`)",
            "unsupported field default",
            "for a field default",
            "parameter",
            "member",
        ),
        (
            "la",
            "`close_sandbox`",
            "(parametrum `box`)",
            "(typus `mut Sandbox`)",
            "(typus `string[8]`)",
            "(membrum `width`)",
            "valor praedefinitus campi non sustinetur",
            "pro valore praedefinito campi",
            "parametrum",
            "membrum",
        ),
    ];
    for (
        locale,
        export,
        param_fragment,
        type_fragment,
        bare_type_fragment,
        field_member_fragment,
        default_msg_fragment,
        default_help_fragment,
        parameter_word,
        member_word,
    ) in cases
    {
        let pack = load_pack(locale);
        let identified = pack
            .render_diagnostic_text(
                &Diagnostic::from_id_bridged(DiagnosticId::InterfaceExportUnrepresentable)
                    .with_arg("export", "close_sandbox")
                    .with_arg("parameter", "box")
                    .with_arg("type", "mut Sandbox")
                    .with_arg("reason", "NominalTypeUnsupported { kind: Struct }"),
            )
            .expect("E1754 renders")
            .expect("E1754 row");
        assert!(
            identified.message.contains(export),
            "{locale}: {}",
            identified.message
        );
        assert!(
            identified.message.contains(param_fragment),
            "{locale}: {}",
            identified.message
        );
        assert!(
            identified.message.contains(type_fragment),
            "{locale}: {}",
            identified.message
        );
        assert!(
            !identified.message.contains(default_msg_fragment),
            "{locale}: {}",
            identified.message
        );
        let identified_help = identified.help.as_deref().expect("E1754 help");
        assert!(
            !identified_help.contains(default_help_fragment),
            "{locale}: {identified_help}"
        );

        // A return-type refusal supplies the type but no parameter: the
        // parameter fragment must not render.
        let return_only = pack
            .render_diagnostic_text(
                &Diagnostic::from_id_bridged(DiagnosticId::InterfaceExportUnrepresentable)
                    .with_arg("export", "label")
                    .with_arg("type", "string[8]")
                    .with_arg("reason", "InferenceTypeUnsupported"),
            )
            .expect("E1754 renders")
            .expect("E1754 row");
        assert!(return_only.message.contains("`label`"), "{locale}");
        assert!(
            return_only.message.contains(bare_type_fragment),
            "{locale}: {}",
            return_only.message
        );
        assert!(
            !return_only.message.contains(parameter_word),
            "{locale}: {}",
            return_only.message
        );
        assert!(
            !return_only.message.contains(member_word),
            "{locale}: {}",
            return_only.message
        );
        assert!(
            !return_only.message.contains(default_msg_fragment),
            "{locale}: {}",
            return_only.message
        );

        // An unidentified refusal (no member/param/type args) degrades to the
        // base sentence without stray fragments.
        let bare = pack
            .render_diagnostic_text(
                &Diagnostic::from_id_bridged(DiagnosticId::InterfaceExportUnrepresentable)
                    .with_arg("export", "routes")
                    .with_arg("reason", "EligibilityContractInvalid"),
            )
            .expect("E1754 renders")
            .expect("E1754 row");
        assert!(
            bare.message.contains("`routes`"),
            "{locale}: {}",
            bare.message
        );
        assert!(!bare.message.contains("()"), "{locale}: {}", bare.message);
        assert!(
            !bare.message.contains(member_word),
            "{locale}: {}",
            bare.message
        );
        assert!(
            !bare.message.contains(parameter_word),
            "{locale}: {}",
            bare.message
        );
        assert!(
            !bare.message.contains(default_msg_fragment),
            "{locale}: {}",
            bare.message
        );

        // A field-default refusal names the class and member, reports the
        // default cause and initializer guidance, and never dumps raw `reason`.
        let field_default = pack
            .render_diagnostic_text(
                &Diagnostic::from_id_bridged(DiagnosticId::InterfaceExportUnrepresentable)
                    .with_arg("export", "Tile")
                    .with_arg("member", "width")
                    .with_arg("field_default", "")
                    .with_arg("reason", "FieldDefaultUnsupported"),
            )
            .expect("E1754 renders")
            .expect("E1754 row");
        assert!(
            field_default.message.contains("`Tile`"),
            "{locale}: {}",
            field_default.message
        );
        assert!(
            field_default.message.contains(field_member_fragment),
            "{locale}: {}",
            field_default.message
        );
        assert!(
            field_default.message.contains(default_msg_fragment),
            "{locale}: {}",
            field_default.message
        );
        assert!(
            !field_default.message.contains(parameter_word),
            "{locale}: {}",
            field_default.message
        );
        assert!(
            !field_default.message.contains("FieldDefaultUnsupported"),
            "{locale}: {}",
            field_default.message
        );
        let default_help = field_default.help.as_deref().expect("E1754 help");
        assert!(
            default_help.contains(default_help_fragment),
            "{locale}: {default_help}"
        );
        assert!(
            !default_help.contains("FieldDefaultUnsupported"),
            "{locale}: {default_help}"
        );
    }
}

/// The saves-type rows the translated packs gained were double-escaped:
/// `\\uXXXX` inside a TOML basic string decodes to literal `\uXXXX` text instead
/// of the intended characters, and `\\\"` to a visible `\"`. Rendering E1912 and
/// E1913 in ru, vi, zh-Hans and zh-Hant must produce the real translated prose
/// with the `en` row's structure — named `{value}` argument and real `"` quoting
/// of the example payload — and never surface a backslash or escape-sequence text.
#[test]
fn saves_type_rows_render_real_unicode_in_translated_packs() {
    assert_eq!(
        DiagnosticId::BackwardSavesTypeWithoutForwardSaved.code(),
        "E1912"
    );
    assert_eq!(DiagnosticId::BackwardSavesTypeInvalidValue.code(), "E1913");
    let cases = [
        (
            "ru",
            "нельзя использовать без",
            "напишите",
            "должен быть строкой",
            "напишите",
        ),
        (
            "vi",
            "không thể dùng",
            "hãy viết",
            "phải là chuỗi",
            "hãy viết",
        ),
        (
            "zh-Hans",
            "不能脱离",
            "请与",
            "必须是命名保存类型的字符串",
            "请写",
        ),
        (
            "zh-Hant",
            "不能脫離",
            "請與",
            "必須是命名保存類型的字串",
            "請寫",
        ),
    ];
    for (locale, without_word, without_help_word, invalid_word, invalid_help_word) in cases {
        let pack = load_pack(locale);
        let without = pack
            .render_diagnostic_text(&Diagnostic::from_id_bridged(
                DiagnosticId::BackwardSavesTypeWithoutForwardSaved,
            ))
            .expect("E1912 renders")
            .expect("E1912 row");
        assert!(
            without.message.contains(without_word),
            "{locale} E1912: {}",
            without.message
        );
        let without_help = without.help.expect("E1912 help row");
        assert!(
            without_help.contains(without_help_word)
                && without_help.contains("forward_saved = \"name\""),
            "{locale} E1912 help: {without_help}"
        );
        let invalid = pack
            .render_diagnostic_text(
                &Diagnostic::from_id_bridged(DiagnosticId::BackwardSavesTypeInvalidValue)
                    .with_arg("value", "42"),
            )
            .expect("E1913 renders")
            .expect("E1913 row");
        assert!(
            invalid.message.contains(invalid_word) && invalid.message.contains("`42`"),
            "{locale} E1913: {}",
            invalid.message
        );
        let invalid_help = invalid.help.expect("E1913 help row");
        assert!(
            invalid_help.contains(invalid_help_word)
                && invalid_help.contains("saves_type = \"BlockSaves\""),
            "{locale} E1913 help: {invalid_help}"
        );
        for text in [
            without.message.as_str(),
            without_help.as_str(),
            invalid.message.as_str(),
            invalid_help.as_str(),
        ] {
            assert!(
                !text.contains('\\'),
                "{locale} rendered text must not carry a backslash: {text}"
            );
        }
    }
}

/// E1138 names the `{capta}` keyword once. The `en` row used to read
/// "or a {capta} trap", which rendered the duplicated word ("trap trap"), and
/// the packs that carried that copy kept either a duplicated trap word or the
/// stray untranslated English word. Rendering each installed pack's row must
/// mention the pack's own `capta` spelling at most once per field, and no pack
/// other than `en` — whose own `capta` spelling is "trap" — may print the
/// English word at all.
#[test]
fn failable_conversion_rows_render_the_trap_word_once() {
    assert_eq!(
        DiagnosticId::FailableConversionRequiresHandler.code(),
        "E1138"
    );
    fn words(text: &str) -> Vec<&str> {
        text.split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|token| !token.is_empty())
            .collect()
    }
    for locale in installed_locale_registry().all_ids() {
        let pack = load_pack(locale);
        let trap = pack.keywords["capta"].canonical.clone();
        let rendered = pack
            .render_diagnostic_text(
                &Diagnostic::from_id_bridged(DiagnosticId::FailableConversionRequiresHandler)
                    .with_arg("source", "float")
                    .with_arg("target", "int"),
            )
            .expect("E1138 renders")
            .expect("E1138 row");
        let mut fields = vec![("message", rendered.message.as_str())];
        if let Some(help) = rendered.help.as_deref() {
            fields.push(("help", help));
        }
        for (field, text) in fields {
            let occurrences = words(text)
                .into_iter()
                .filter(|token| *token == trap)
                .count();
            assert!(
                occurrences <= 1,
                "{locale} E1138 {field} repeats the `{trap}` keyword: {text}"
            );
            if locale != "en" {
                assert!(
                    !words(text).contains(&"trap"),
                    "{locale} E1138 {field} carries the stray English word `trap`: {text}"
                );
            }
        }
    }
}

/// W0046 carries the measured score, the active budget, and the configuration
/// surface. The rows used to print "function exceeds the complexity budget"
/// with none of the numbers and no pointer at the budget's configuration; the
/// rendered message must carry the function and both numbers, and the help
/// must name the real knobs (`[check] complexity-budget` in `faber.toml`,
/// `--complexity-budget` on `faber check`, and the kernel variants). Every
/// installed pack renders the enriched row, not only the `en`/`la` contract.
#[test]
fn complexity_budget_rows_render_score_limit_and_budget_knobs() {
    assert_eq!(DiagnosticId::ComplexityBudgetExceeded.code(), "W0046");
    for locale in installed_locale_registry().all_ids() {
        let pack = load_pack(locale);
        let rendered = pack
            .render_diagnostic_text(
                &Diagnostic::from_id_bridged(DiagnosticId::ComplexityBudgetExceeded)
                    .with_arg("function", "extract")
                    .with_arg("score", "18")
                    .with_arg("budget", "12")
                    .with_arg("top", "branches/guards 12"),
            )
            .expect("W0046 renders")
            .expect("W0046 row");
        let message = rendered.message;
        assert!(
            message.contains("extract") && message.contains("18") && message.contains("12"),
            "{locale} W0046 must render the function, score, and budget: {message}"
        );
        let help = rendered.help.expect("W0046 help row");
        assert!(
            help.contains("complexity-budget") && help.contains("faber.toml"),
            "{locale} W0046 help must name the manifest budget key: {help}"
        );
        assert!(
            help.contains("--complexity-budget") && help.contains("--kernel-complexity-budget"),
            "{locale} W0046 help must name the CLI budget flags: {help}"
        );
    }
}

/// Every installed pack supplies all category labels and the empty case.
#[test]
fn complexity_budget_rows_have_localized_category_labels() {
    for locale in installed_locale_registry().all_ids() {
        let pack = load_pack(locale);
        let labels = &pack.diagnostics["W0046"].complexity_labels;
        assert_eq!(labels.len(), 7, "{locale}");
        assert!(
            labels.iter().all(|label| !label.trim().is_empty()),
            "{locale}"
        );
        for active in 0..=6 {
            let mut diagnostic =
                Diagnostic::from_id_bridged(DiagnosticId::ComplexityBudgetExceeded)
                    .with_arg("function", "quote")
                    .with_arg("score", "2")
                    .with_arg("budget", "0");
            for (index, key) in [
                "complexity_branches",
                "complexity_nesting",
                "complexity_loops",
                "complexity_logical",
                "complexity_handlers",
                "complexity_closures",
            ]
            .iter()
            .enumerate()
            {
                diagnostic = diagnostic.with_arg(key, if index == active { "1" } else { "0" });
            }
            let message = pack
                .render_diagnostic_text(&diagnostic)
                .unwrap()
                .unwrap()
                .message;
            let expected = if active == 6 {
                labels[6].clone()
            } else {
                format!("{} 1", labels[active])
            };
            assert!(message.contains(&expected), "{locale}: {message}");
        }
    }
}

#[test]
fn codegen_refusal_without_an_issue_row_keeps_the_backend_message() {
    let pack = radix_semantic::locale::latin_locale_pack();
    let diagnostic = Diagnostic::codegen_error("clif target declines: stepped cursor stream")
        .with_arg("issue", "clif-subset");
    assert_eq!(diagnostic.phase, DiagnosticPhase::Codegen);

    let rendered = pack
        .render_diagnostic_text(&diagnostic)
        .expect("backend refusal text renders")
        .expect("the CODEGEN001 envelope exists");
    assert!(rendered.message.contains("stepped cursor stream"));
    assert!(!rendered.message.contains("locale pack missing row"));
}

#[test]
fn latin_pack_includes_translated_range_reduction_issues() {
    const IDS: &[DiagnosticId] = &[
        DiagnosticId::ReductionRangeSourceApud,
        DiagnosticId::ReductionRangeSourceGrouped,
        DiagnosticId::ReductionRangeSourceLane,
        DiagnosticId::ReductionRangeSourcePositional,
        DiagnosticId::ReductionRangeSourceRequiresBody,
    ];

    let english = load_pack("en");
    let latin = load_pack("la");
    for &id in IDS {
        let code = id.code();
        let english_row = english
            .diagnostics
            .get(code)
            .unwrap_or_else(|| panic!("en.{code} ({id:?}) must be present"));
        let latin_row = latin
            .diagnostics
            .get(code)
            .unwrap_or_else(|| panic!("la.{code} ({id:?}) must be present"));

        assert_ne!(
            latin_row.message, english_row.message,
            "la.{code} ({id:?}) should have Latin message text"
        );
        assert_ne!(
            latin_row.help, english_row.help,
            "la.{code} ({id:?}) should have Latin help text"
        );
        assert_eq!(
            required_placeholders(&latin_row.message),
            required_placeholders(&english_row.message),
            "la.{code} ({id:?}) message placeholders must match en"
        );
        assert_eq!(
            latin_row.help.as_deref().map(required_placeholders),
            english_row.help.as_deref().map(required_placeholders),
            "la.{code} ({id:?}) help placeholders must match en"
        );
    }
}

/// Required `{name}` placeholders of one template string.
fn required_placeholders(template: &str) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    let mut rest = template;
    while let Some(start) = rest.find('{') {
        let after = &rest[start + 1..];
        let Some(end) = after.find('}') else { break };
        let name = &after[..end];
        if !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            names.insert(name.to_owned());
        }
        rest = &after[end + 1..];
    }
    names
}

/// Arg names the emit sites of `id` supply.
fn supplied_args(id: DiagnosticId) -> BTreeSet<&'static str> {
    if id == DiagnosticId::FunctionBodyAbsent {
        let result = radix_parser::parse(radix_lexer::lex_with_locale_pack(
            "functio parse(textus s) → textus\n",
            &load_pack("la"),
        ));
        let error = result
            .errors
            .iter()
            .find(|err| err.kind == radix_parser::ParseErrorKind::FunctionBodyAbsent)
            .expect("a bodyless function reports FunctionBodyAbsent");
        return error.args.iter().map(|arg| arg.name).collect();
    }
    SUPPLIED
        .iter()
        .find(|(candidate, _)| *candidate == id)
        .map(|(_, args)| args.iter().copied().collect())
        .unwrap_or_default()
}

fn unsupplied_placeholders(pack: &LocalePack, id: DiagnosticId) -> BTreeSet<String> {
    let Some(row) = pack.diagnostics.get(id.code()) else {
        return BTreeSet::new();
    };
    let mut names = required_placeholders(&row.message);
    if let Some(help) = &row.help {
        names.extend(required_placeholders(help));
    }
    let supplied = supplied_args(id);
    names
        .into_iter()
        .filter(|name| {
            !supplied.contains(name.as_str())
                && !pack.keywords.contains_key(name.as_str())
                && !pack.types.contains_key(name.as_str())
        })
        .collect()
}

/// Base diagnostic rows checked for placeholder completeness alongside [`SUPPLIED`].
const BASE_CHECKED_IDS: &[DiagnosticId] = &[
    DiagnosticId::CodegenSourceReemissionFailed,
    DiagnosticId::CliProgramRequired,
    DiagnosticId::CliExitExpressionUnsupported,
    DiagnosticId::InlineComment,
    DiagnosticId::LexError,
    DiagnosticId::DeclarationInvalid,
    DiagnosticId::FunctionNameAbsent,
    DiagnosticId::FunctionBodyAbsent,
    DiagnosticId::ClassNameAbsent,
    DiagnosticId::ClassBodyAbsent,
    DiagnosticId::ParameterInvalid,
    DiagnosticId::ModifierInvalid,
    DiagnosticId::ModifierDuplicate,
    DiagnosticId::StatementInvalid,
    DiagnosticId::ConditionAbsent,
    DiagnosticId::PatternInvalid,
    DiagnosticId::CaseArmInvalid,
    DiagnosticId::CaseValueInvalid,
    DiagnosticId::ThereforeWrongContext,
    DiagnosticId::ThenWrongContext,
    DiagnosticId::ExpressionInvalid,
    DiagnosticId::LiteralInvalid,
    DiagnosticId::OperatorInvalid,
    DiagnosticId::UnterminatedGroup,
    DiagnosticId::CallArgumentInvalid,
    DiagnosticId::MemberAccessInvalid,
    DiagnosticId::AssignmentTargetInvalid,
    DiagnosticId::TypeInvalid,
    DiagnosticId::TypeAnnotationInvalid,
    DiagnosticId::UnterminatedTypeParams,
    DiagnosticId::CommentPlacementInvalid,
    DiagnosticId::PackageBuildFailed,
    DiagnosticId::VariableUndefined,
    DiagnosticId::FunctionUndefined,
    DiagnosticId::CircularDependency,
    DiagnosticId::LoweringError,
    DiagnosticId::TypeMismatch,
    DiagnosticId::CastInvalid,
    DiagnosticId::ConversionInvalid,
    DiagnosticId::ImmutableAssignment,
    DiagnosticId::SemanticUseAfterMove,
    DiagnosticId::SemanticBorrowOfMoved,
    DiagnosticId::CannotMoveOut,
    DiagnosticId::AssignToImmutableBorrow,
    DiagnosticId::ModeMismatch,
    DiagnosticId::UseBeforeInit,
    DiagnosticId::StaticInitializerInvalid,
    DiagnosticId::PartitionRecordInvalid,
    DiagnosticId::PartitionRecordSerializeFailed,
    DiagnosticId::KernelSerializedOnDevice,
    DiagnosticId::LocaleSpellingDeprecated,
    DiagnosticId::DeprecatedApiUse,
    DiagnosticId::RadixAnnotationDeprecated,
    DiagnosticId::SurvivingLoopFault,
    DiagnosticId::DeclinedUnitStrideVectorization,
    DiagnosticId::LocaleKeywordSuggestion,
    DiagnosticId::MixedScriptIdentifier,
    DiagnosticId::FormatterSectionWarning,
    DiagnosticId::WarnUnusedVariable,
    DiagnosticId::WarnUnusedImport,
    DiagnosticId::WarnUnusedFunction,
    DiagnosticId::WarnUnreachableCode,
    DiagnosticId::WarnUnnecessaryCast,
    DiagnosticId::TargetNoop,
    DiagnosticId::WarnExplicitUnknownAnnotation,
    DiagnosticId::WarnUnnecessaryMut,
    DiagnosticId::WarnMonomorphicHoleSolvedToUnion,
    DiagnosticId::WarnUnionHoleSolvedMonomorphically,
    DiagnosticId::WarnPreferStringTemplate,
    DiagnosticId::WarnEmptyMarkerShadowing,
    DiagnosticId::WarnTypeTestMemberAbsent,
    DiagnosticId::WarnUnionNoCommonMembers,
    DiagnosticId::WarnUnionMethodSignatureShadowed,
    DiagnosticId::WarnPositionalLaneParam,
    DiagnosticId::PreferGuillemetQuote,
    DiagnosticId::WarnTrapErrorChannelEmpty,
    DiagnosticId::WarnBatchHostSync,
];

fn checked_base_ids() -> Vec<DiagnosticId> {
    let mut ids: Vec<DiagnosticId> = DIAGNOSTIC_CODES
        .iter()
        .map(|entry| entry.id)
        .filter(|id| {
            BASE_CHECKED_IDS.contains(id)
                || SUPPLIED.iter().any(|(supplied_id, _)| supplied_id == id)
        })
        .collect();
    ids.sort_by_key(|id| id.code());
    ids.dedup();
    ids
}

#[test]
fn every_pack_placeholder_is_supplied_by_its_emit_sites() {
    let mut failures = Vec::new();
    let checked = checked_base_ids();
    for locale in installed_locale_registry().all_ids() {
        let pack = load_pack(locale);
        for &id in &checked {
            if KNOWN_GAPS.iter().any(|(c, _)| *c == id) {
                continue;
            }
            let missing = unsupplied_placeholders(&pack, id);
            if !missing.is_empty() {
                failures.push(format!(
                    "{locale}.{} ({id:?}): unsupplied {missing:?}",
                    id.code()
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "placeholder mismatches:\n{}",
        failures.join("\n")
    );
}

#[test]
fn known_gaps_are_still_gaps() {
    for locale in installed_locale_registry().all_ids() {
        let pack = load_pack(locale);
        for &(id, placeholder) in KNOWN_GAPS {
            if !pack.diagnostics.contains_key(id.code()) {
                continue;
            }
            let missing = unsupplied_placeholders(&pack, id);
            assert!(
                missing.contains(placeholder),
                "{locale}.{} ({id:?}) no longer lacks `{placeholder}`: remove it from KNOWN_GAPS",
                id.code()
            );
        }
    }
}

#[test]
fn supplied_codes_render_in_every_pack() {
    for locale in installed_locale_registry().all_ids() {
        let pack = load_pack(locale);
        let ids = SUPPLIED
            .iter()
            .map(|(id, _)| *id)
            .chain([DiagnosticId::FunctionBodyAbsent]);
        for id in ids {
            let code = id.code();
            if ROW_IN_LA_AND_EN_ONLY.contains(&id)
                && !matches!(locale, "la" | "en")
                && !pack.diagnostics.contains_key(code)
            {
                continue;
            }
            let mut diagnostic = Diagnostic::from_id_bridged(id);
            for name in supplied_args(id) {
                diagnostic = diagnostic.with_arg(name, "x");
            }
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale}.{code} ({id:?}): {err}"));
            rendered.unwrap_or_else(|| panic!("{locale}.{code} ({id:?}): no pack row"));
        }
    }
}

/// An `en` diagnostic prints the `en` declaration keyword, never the Latin
/// `functio`/`genus`: the emit sites pass no keyword arg, so the pack's
/// keyword binding decides the spelling.
#[test]
fn en_declaration_diagnostics_print_en_keywords() {
    use radix_parser::ParseErrorKind;

    let pack = load_pack("en");
    let la = load_pack("la");
    let cases = [
        (
            "functio () → vacuum {}\n",
            ParseErrorKind::FunctionNameAbsent,
            DiagnosticId::FunctionNameAbsent,
            "fn",
            "functio",
        ),
        (
            "functio parse(textus s) → textus\n",
            ParseErrorKind::FunctionBodyAbsent,
            DiagnosticId::FunctionBodyAbsent,
            "fn",
            "functio",
        ),
        (
            "genus {}\n",
            ParseErrorKind::ClassNameAbsent,
            DiagnosticId::ClassNameAbsent,
            "class",
            "genus",
        ),
        (
            "genus Nomen\n",
            ParseErrorKind::ClassBodyAbsent,
            DiagnosticId::ClassBodyAbsent,
            "class",
            "genus",
        ),
    ];
    for (source, kind, id, en_keyword, latin_keyword) in cases {
        let result = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &la));
        let error = result
            .errors
            .iter()
            .find(|err| err.kind == kind)
            .unwrap_or_else(|| panic!("{kind:?} not reported for {source:?}"));
        assert_eq!(error.diagnostic_id, Some(id));
        let code = id.code();
        let mut diagnostic = Diagnostic::from_id_bridged(id);
        for arg in &error.args {
            if arg.name != "issue" {
                diagnostic = diagnostic.with_arg(arg.name, arg.value.clone());
            }
        }
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .unwrap_or_else(|err| panic!("en.{code}: {err}"))
            .unwrap_or_else(|| panic!("en.{code}: no pack row"));
        let quoted = format!("`{en_keyword}`");
        assert!(
            rendered.message.contains(&quoted),
            "en.{code} message should name {quoted}: {}",
            rendered.message
        );
        let latin_quoted = format!("`{latin_keyword}`");
        assert!(
            !rendered.message.contains(&latin_quoted),
            "en.{code} message must not print {latin_quoted}: {}",
            rendered.message
        );
        if let Some(help) = rendered.help {
            assert!(
                !help.contains(&latin_quoted),
                "en.{code} help must not print {latin_quoted}: {help}"
            );
        }
    }
}

/// An `en` file's parse diagnostics print the file locale's own keyword, not
/// the Latin literal: the emit sites pass no `functio` / `genus` arg, so the
/// pack keyword binding supplies the spelling.
#[test]
fn declaration_parse_messages_use_the_pack_keyword() {
    let cases = [
        (
            "functio () → textus {}\n",
            radix_parser::ParseErrorKind::FunctionNameAbsent,
            DiagnosticId::FunctionNameAbsent,
            "functio",
        ),
        (
            "functio parse(textus s) → textus\n",
            radix_parser::ParseErrorKind::FunctionBodyAbsent,
            DiagnosticId::FunctionBodyAbsent,
            "functio",
        ),
        (
            "genus {}\n",
            radix_parser::ParseErrorKind::ClassNameAbsent,
            DiagnosticId::ClassNameAbsent,
            "genus",
        ),
        (
            "genus Nomen\n",
            radix_parser::ParseErrorKind::ClassBodyAbsent,
            DiagnosticId::ClassBodyAbsent,
            "genus",
        ),
    ];
    let pack = load_pack("en");
    let la = load_pack("la");
    let spelling = |key: &str| {
        pack.keywords
            .get(key)
            .expect("keyword binding")
            .canonical
            .clone()
    };
    assert_ne!(
        spelling("functio"),
        "functio",
        "en must spell functio differently"
    );
    for (source, kind, id, keyword) in cases {
        let result = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &la));
        let error = result
            .errors
            .iter()
            .find(|err| err.kind == kind)
            .unwrap_or_else(|| panic!("{kind:?} not reported for {source:?}"));
        assert!(
            error.args.iter().all(|arg| arg.name != keyword),
            "{kind:?} must not pass a literal `{keyword}` arg"
        );
        let code = id.code();
        let mut diagnostic = Diagnostic::from_id_bridged(id);
        for arg in &error.args {
            if arg.name != "issue" {
                diagnostic = diagnostic.with_arg(arg.name, arg.value.clone());
            }
        }
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .expect("renders")
            .expect("pack row");
        let want = format!("`{}`", spelling(keyword));
        assert!(
            rendered.message.contains(&want),
            "{code}: {}",
            rendered.message
        );
        assert!(
            !rendered.message.contains(&format!("`{keyword}`")),
            "{code}: {}",
            rendered.message
        );
    }
}

#[test]
fn pt_br_length_diagnostics_render_localized_method() {
    let pack = load_pack("pt-BR");
    for id in [
        DiagnosticId::LengthIsMethod,
        DiagnosticId::IntervalLongitudoBound,
    ] {
        let rendered = pack
            .render_diagnostic_text(&Diagnostic::from_id_bridged(id))
            .unwrap()
            .unwrap();
        assert!(rendered.message.contains("`comprimento`"), "{id:?}");
        assert!(
            rendered.help.unwrap().contains("`.comprimento()`"),
            "{id:?}"
        );
    }
}

#[test]
fn bounded_named_place_and_capture_render_localized_guidance() {
    for locale in ["en", "la"] {
        let pack = load_pack(locale);
        for id in [
            DiagnosticId::BoundedBufferNamedPlace,
            DiagnosticId::BoundedBufferCapture,
            DiagnosticId::ExplicitValueNeedsMarker,
        ] {
            let diagnostic = Diagnostic::from_id_bridged(id).with_arg("name", "values");
            let rendered = pack.render_diagnostic_text(&diagnostic).unwrap().unwrap();
            assert!(rendered.message.contains("values"));
            let help = rendered.help.unwrap();
            for keyword in if locale == "en" {
                ["copy", "own", "ref"]
            } else {
                ["exemplum", "penes", "de"]
            } {
                assert_eq!(
                    help.split(|c: char| !c.is_alphanumeric() && c != '_')
                        .any(|word| word == keyword),
                    id != DiagnosticId::BoundedBufferCapture,
                    "{locale} {id:?}: {help}"
                );
            }
            if id == DiagnosticId::BoundedBufferCapture {
                assert!(help.contains(if locale == "en" {
                    "closure parameter"
                } else {
                    "parametrum clausurae"
                }));
            }
        }
    }
}

#[test]
fn conversio_via_policy_param_mismatch_renders_in_both_packs() {
    for locale in ["en", "la"] {
        let id = DiagnosticId::ConversionViaPolicyParamMismatch;
        let diagnostic = Diagnostic::from_id_bridged(id).with_arg("hint", "hex");
        let rendered = load_pack(locale)
            .render_diagnostic_text(&diagnostic)
            .expect("diagnostic renders")
            .expect("flat row exists");
        assert!(
            rendered.message.contains("hex"),
            "{locale}: {}",
            rendered.message
        );
        assert!(
            rendered.help.is_some_and(|help| !help.is_empty()),
            "{locale}"
        );
    }
}

#[test]
fn conversio_via_policy_param_inferred_sink_renders_in_both_packs() {
    for locale in ["en", "la"] {
        let id = DiagnosticId::ConversionViaPolicyParamInferredSink;
        let diagnostic = Diagnostic::from_id_bridged(id);
        let rendered = load_pack(locale)
            .render_diagnostic_text(&diagnostic)
            .expect("diagnostic renders")
            .expect("flat row exists");
        assert!(!rendered.message.is_empty(), "{locale}");
        assert!(
            rendered.help.is_some_and(|help| !help.is_empty()),
            "{locale}"
        );
    }
}

#[test]
fn reducta_param_requires_expected_type_renders_in_both_packs() {
    for locale in ["en", "la"] {
        let diagnostic = Diagnostic::from_id(
            DiagnosticId::ReductionParamRequiresExpectedType,
            "reduction parameter requires expected type",
        );
        let rendered = load_pack(locale)
            .render_diagnostic_text(&diagnostic)
            .expect("diagnostic renders")
            .expect("E1791 row exists");
        assert!(!rendered.message.is_empty(), "{locale}");
        assert!(
            rendered.help.is_some_and(|help| !help.is_empty()),
            "{locale}"
        );
    }
}

#[test]
fn output_guidance_qualifies_console_print_in_translated_packs() {
    for locale in installed_locale_registry().all_ids() {
        if locale == "en" || locale == "la" {
            continue;
        }
        let pack = load_pack(locale);
        let print = &pack.keywords.get("nota").unwrap().canonical;
        for id in [DiagnosticId::OutputWordShadowed, DiagnosticId::WriteCallee] {
            let diagnostic = Diagnostic::from_id_bridged(id)
                .with_arg("word", "warn")
                .with_arg("binding", "warn")
                .with_arg("binding_kind", "variable")
                .with_arg("spelling", "warn");
            let help = pack
                .render_diagnostic_text(&diagnostic)
                .unwrap()
                .unwrap()
                .help
                .unwrap();
            assert!(
                help.contains(&format!("`{print}`")),
                "{locale} {id:?}: {help}"
            );
            assert!(
                help.contains("console.print(...)"),
                "{locale} {id:?}: {help}"
            );
        }
        let diagnostic = Diagnostic::from_id_bridged(DiagnosticId::BuiltinWordShadowed)
            .with_arg("word", "warn")
            .with_arg("rename", "");
        let help = pack
            .render_diagnostic_text(&diagnostic)
            .unwrap()
            .unwrap()
            .help
            .unwrap();
        assert!(!help.contains("console.print"), "{locale}: {help}");
        assert!(!help.contains("x.warn"), "{locale}: {help}");
    }
}

/// E0535 emits no args, so the French row must resolve `{longitudo}` from the
/// pack's own intrinsic rows and name the French spelling `longueur`.
#[test]
fn french_length_is_method_row_names_the_french_intrinsic() {
    let pack = load_pack("fr");
    let diagnostic = Diagnostic::from_id_bridged(DiagnosticId::LengthIsMethod);
    let rendered = pack
        .render_diagnostic_text(&diagnostic)
        .expect("diagnostic template")
        .expect("E0535 row");
    assert!(
        rendered.message.contains("`longueur`") && !rendered.message.contains("length"),
        "message should name the French intrinsic: {}",
        rendered.message
    );
    let help = rendered.help.expect("help text");
    assert!(
        help.contains(".longueur()") && !help.contains("length"),
        "help should spell the call: {help}"
    );
}

/// A `keyword` argument carries the canonical keyword identity, not a reader
/// spelling. The renderer projects it through the active pack, so a localized
/// message names the same word as its help instead of printing the Latin key
/// inside English prose. The arguments come from the real analysis pipeline for
/// an `en` file, and the Latin pack keeps its own spelling.
#[test]
fn semantic_control_flow_messages_project_the_canonical_keyword_argument() {
    let en = load_pack("en");
    let la = load_pack("la");

    let render = |source: &str, reader: &LocalePack, renderer: &LocalePack, id: DiagnosticId| {
        let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, reader));
        assert!(parsed.errors.is_empty(), "parse: {:?}", parsed.errors);
        let program = parsed.program.as_ref().expect("program");
        let mut config = radix_semantic::PassConfig::base();
        config.locale_pack = Some(reader.clone());
        let result = radix_semantic::analyze(program, &config, &mut parsed.interner);
        let error = result
            .diagnostics
            .iter()
            .find(|error| error.diagnostic_id == Some(id))
            .unwrap_or_else(|| panic!("{id:?} not reported: {:?}", result.diagnostics));
        assert!(
            error.args.iter().any(|arg| arg.name == "keyword"),
            "{id:?} should attach a canonical keyword argument: {:?}",
            error.args
        );
        let mut diagnostic = Diagnostic::from_id_bridged(id);
        for arg in &error.args {
            diagnostic = diagnostic.with_arg(arg.name, arg.value.clone());
        }
        renderer
            .render_diagnostic_text(&diagnostic)
            .expect("diagnostic renders")
            .expect("pack row exists")
    };

    let outside = render("return 1\n", &en, &en, DiagnosticId::ReturnOutsideFunction);
    assert_eq!(outside.message, "return outside function");
    let outside_help = outside.help.expect("help text");
    assert!(
        outside_help.contains("`return`") && !outside_help.contains("redde"),
        "help should spell the reader keyword: {outside_help}"
    );

    let break_outside = render("break\n", &en, &en, DiagnosticId::BreakOutsideBreakable);
    assert_eq!(break_outside.message, "break outside breakable block");

    let continue_outside = render("continue\n", &en, &en, DiagnosticId::ContinueOutsideLoop);
    assert_eq!(continue_outside.message, "continue outside loop");

    let absent_return_type = render(
        "fn main() { return 1 }\n",
        &en,
        &en,
        DiagnosticId::ReturnRequiresReturnType,
    );
    assert_eq!(
        absent_return_type.message,
        "return requires an explicit normal return type"
    );
    assert!(
        !absent_return_type.message.contains("redde"),
        "message must not print the Latin key: {}",
        absent_return_type.message
    );

    let latin = render("redde 1\n", &la, &la, DiagnosticId::ReturnOutsideFunction);
    assert!(
        latin.message.contains("`redde`") && !latin.message.contains("return"),
        "Latin keeps the Latin keyword: {}",
        latin.message
    );

    let latin_absent_return_type = render(
        "functio main() { redde 1 }\n",
        &la,
        &la,
        DiagnosticId::ReturnRequiresReturnType,
    );
    assert!(
        latin_absent_return_type.message.contains("`redde`")
            && !latin_absent_return_type.message.contains("return"),
        "Latin keeps the Latin keyword: {}",
        latin_absent_return_type.message
    );
    let latin_absent_help = latin_absent_return_type.help.expect("help text");
    assert!(
        latin_absent_help.contains("`→ T`") && !latin_absent_help.contains("vacuum"),
        "Latin keeps the issue-specific help: {latin_absent_help}"
    );
}

#[test]
fn positional_variant_diagnostic_guides_braced_construction() {
    for (locale, keyword) in [("en", "variant"), ("la", "finge")] {
        let pack = load_pack(locale);
        let diagnostic = Diagnostic::from_id_bridged(DiagnosticId::PositionalVariantConstructor);
        let rendered = pack.render_diagnostic_text(&diagnostic).unwrap().unwrap();
        let help = rendered.help.unwrap();
        assert!(help.contains(keyword), "{locale}: {help}");
        assert!(
            help.contains(if locale == "en" { "braced" } else { "campis" }),
            "{locale}: {help}"
        );
    }
}

/// `E0411` (`WrongLocaleKeyword`) carries the authored foreign token in
/// `keyword` and the reader pack's spelling in `expected`. Rendering must not
/// project `keyword` through the active pack's keyword table (otherwise
/// `functio` in `en` would render as `fn` in both message and help).
#[test]
fn wrong_locale_keyword_preserves_authored_token_and_expected_spelling() {
    let en = load_pack("en");
    let la = load_pack("la");

    let parsed_en = radix_parser::parse(radix_lexer::lex_with_locale_pack(
        "functio f() → signed { return 1 }\n",
        &en,
    ));
    let error = parsed_en
        .errors
        .iter()
        .find(|e| e.diagnostic_id == Some(DiagnosticId::WrongLocaleKeyword))
        .unwrap_or_else(|| panic!("expected E0411: {:?}", parsed_en.errors));
    let mut diagnostic = Diagnostic::from_id_bridged(DiagnosticId::WrongLocaleKeyword);
    for arg in &error.args {
        diagnostic = diagnostic.with_arg(arg.name, arg.value.clone());
    }

    let rendered_en = en
        .render_diagnostic_text(&diagnostic)
        .expect("E0411 renders in en")
        .expect("en pack owns E0411");
    assert_eq!(
        rendered_en.message,
        "keyword `functio` is not declared on this reader surface"
    );
    assert_eq!(
        rendered_en.help.as_deref(),
        Some("use `fn` for this file's reader locale")
    );

    // Every installed non-Latin pack whose `functio` spelling differs from
    // `functio` must keep the authored foreign `functio` in `{keyword}` and
    // render its own spelling in `{expected}`.
    for locale in installed_locale_registry().all_ids() {
        let pack = load_pack(locale);
        let expected = pack.keywords["functio"].canonical.clone();
        if expected == "functio" {
            continue;
        }
        let diag = Diagnostic::from_id_bridged(DiagnosticId::WrongLocaleKeyword)
            .with_arg("keyword", "functio")
            .with_arg("expected", expected.clone());
        let rendered = pack
            .render_diagnostic_text(&diag)
            .unwrap_or_else(|err| panic!("{locale}: {err}"))
            .unwrap_or_else(|| panic!("{locale}: missing E0411 row"));
        assert!(
            rendered.message.contains("`functio`"),
            "{locale}: message should preserve authored `functio`: {:?}",
            rendered.message
        );
        assert!(
            !rendered.message.contains(&format!("`{expected}`")),
            "{locale}: message must not substitute expected `{expected}`: {:?}",
            rendered.message
        );
        let help = rendered
            .help
            .unwrap_or_else(|| panic!("{locale}: missing E0411 help"));
        assert!(
            help.contains(&format!("`{expected}`")),
            "{locale}: help should suggest `{expected}`: {help:?}"
        );
    }

    // Symmetric check in `la`: foreign English keyword token stays authored in
    // message while help suggests the active Latin spelling.
    let parsed_la = radix_parser::parse(radix_lexer::lex_with_locale_pack(
        "@ cli { nomen = false }\nfunctio probe() {}\n",
        &la,
    ));
    let error_la = parsed_la
        .errors
        .iter()
        .find(|e| e.diagnostic_id == Some(DiagnosticId::WrongLocaleKeyword))
        .unwrap_or_else(|| panic!("expected E0411 in la: {:?}", parsed_la.errors));
    let mut diag_la = Diagnostic::from_id_bridged(DiagnosticId::WrongLocaleKeyword);
    for arg in &error_la.args {
        diag_la = diag_la.with_arg(arg.name, arg.value.clone());
    }
    let rendered_la = la
        .render_diagnostic_text(&diag_la)
        .expect("E0411 renders in la")
        .expect("la pack owns E0411");
    assert_eq!(
        rendered_la.message,
        "vocabulum `false` in hac superficie lectoris declaratum non est"
    );
    assert_eq!(
        rendered_la.help.as_deref(),
        Some("utere `falsum` pro lingua lectoris huius fasciculi")
    );
}

#[test]
fn tuple_arity_rendered_counts() {
    let pack = LocalePack::from_toml_path(radix_semantic::locale::workspace_locale_pack_path("en"))
        .expect("English locale pack");
    for (values, expected_message) in [
        (
            "a, b, a",
            Some("tuple construction has 3 elements but type has 2"),
        ),
        (
            "a",
            Some("tuple construction has 1 elements but type has 2"),
        ),
        ("a, b", None),
    ] {
        let source = format!(
            "functio make_pair(f32 a, f32 b) → iuncta<f32, f32> {{ redde iuncta<f32, f32> [{values}] }}"
        );
        let result = analyze_source_la(&source);
        let errors: Vec<_> = result
            .diagnostics
            .iter()
            .filter(|error| {
                error.diagnostic_id == Some(DiagnosticId::TupleConstructionArityMismatch)
            })
            .collect();
        if let Some(expected_message) = expected_message {
            assert_eq!(errors.len(), 1, "{:?}", result.diagnostics);
            let error = errors[0];
            let start = source.find(&format!("[{values}]")).unwrap() + 1;
            assert_eq!(error.span.start as usize, start);
            assert_eq!(error.span.end as usize, start + 1);
            let diagnostic =
                Diagnostic::from_id_bridged(DiagnosticId::TupleConstructionArityMismatch)
                    .with_args(error.args.clone());
            let rendered = pack.render_diagnostic_text(&diagnostic).unwrap().unwrap();
            assert_eq!(rendered.message, expected_message);
        } else {
            assert!(result.success(), "{:?}", result.diagnostics);
            assert!(errors.is_empty());
        }
    }
}

#[test]
fn await_non_promise_renders_english_await() {
    let fixture = include_str!(
        "../../../corpus/behavior/async-await/rejects-exspecta-non-promissum-operand/main.fab"
    );
    let latin = fixture.split_once("+++ faber\n").unwrap().1;
    let english = "main async { await 1 }";
    let en = load_pack("en");
    for (source, reader) in [(latin, load_pack("la")), (english, load_pack("en"))] {
        let mut config = radix_semantic::PassConfig::base();
        config.locale_pack = Some(reader);
        let result = analyze_source_with_config(source, config);
        let error = result
            .diagnostics
            .iter()
            .find(|error| error.diagnostic_id == Some(DiagnosticId::YieldRequiresPromise))
            .unwrap_or_else(|| panic!("missing E0851: {:?}", result.diagnostics));
        assert_eq!(
            &source[error.span.start as usize..error.span.end as usize],
            "1"
        );
        let mut diagnostic =
            Diagnostic::from_id_bridged(error.diagnostic_id.unwrap()).with_span(error.span);
        for arg in &error.args {
            diagnostic = diagnostic.with_arg(arg.name, arg.value.clone());
        }
        let rendered = en.render_diagnostic_text(&diagnostic).unwrap().unwrap();
        assert_eq!(rendered.message, "`await` operand is not a promise");
        assert_eq!(
            rendered.help.as_deref(),
            Some("pass an awaitable promise value to `await`")
        );
    }
    let yield_text = en
        .render_diagnostic_text(&Diagnostic::from_id_bridged(
            DiagnosticId::YieldRequiresGenerator,
        ))
        .unwrap()
        .unwrap();
    assert!(yield_text.message.contains("`yield`"));
    assert!(yield_text.help.unwrap().contains("`yield`"));
}

use radix_target::Target;

#[test]
fn tuple_bounds_rendered() {
    let pack = LocalePack::from_toml_path(radix_semantic::locale::workspace_locale_pack_path("en"))
        .expect("English pack");
    for (index, expected) in [(1, false), (2, true)] {
        let source =
            format!("fn select(tuple<signed, bool> values) → bool {{ return values[{index}] }}");
        let mut config = PassConfig::for_target(Target::HirRust);
        config.locale_pack = Some(pack.clone());
        let result = analyze_source_with_config(&source, config);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        if !expected {
            assert!(errors.is_empty(), "{errors:?}");
            continue;
        }
        let matches: Vec<_> = errors
            .iter()
            .filter(|e| e.diagnostic_id == Some(DiagnosticId::TupleIndexOutOfBounds))
            .collect();
        assert_eq!(matches.len(), 1, "{errors:?}");
        let error = matches[0];
        assert_eq!(
            error.diagnostic_id,
            Some(DiagnosticId::TupleIndexOutOfBounds)
        );
        let mut diagnostic = Diagnostic::from_id_bridged(DiagnosticId::TupleIndexOutOfBounds);
        for arg in &error.args {
            diagnostic = diagnostic.with_arg(arg.name, arg.value.clone());
        }
        let text = pack.render_diagnostic_text(&diagnostic).unwrap().unwrap();
        assert_eq!(text.message, "tuple index 2 out of bounds for arity 2");
        assert_eq!(text.help.as_deref(), Some("maximum valid tuple index: 1"));
    }
}

#[test]
fn tuple_binder_rendered() {
    let fixture = include_str!(
        "../../../corpus/behavior/itera-binder/loop-pattern-failure-uses-binding-position-issue-1/main.fab"
    );
    let source = fixture.split_once("+++ faber\n").unwrap().1;
    let pack = LocalePack::from_toml_path(radix_semantic::locale::workspace_locale_pack_path("la"))
        .unwrap();
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(pack.clone());
    let result = analyze_source_with_config(source, config);
    let error = result
        .diagnostics
        .iter()
        .find(|d| d.diagnostic_id == Some(DiagnosticId::TupleIndexOutOfBounds))
        .expect("binder emits E1082");
    let mut diagnostic = Diagnostic::from_id_bridged(DiagnosticId::TupleIndexOutOfBounds);
    for arg in &error.args {
        diagnostic = diagnostic.with_arg(arg.name, arg.value.clone());
    }
    let text = pack.render_diagnostic_text(&diagnostic).unwrap().unwrap();
    assert_eq!(text.message, "index iunctae 1 extra fines pro aritate 1");
    assert_eq!(text.help.as_deref(), Some("index validus maximus tupli: 0"));
}

#[test]
fn tuple_empty_rest_bounds_rendered() {
    // Binding every labeled field constructs a real zero-element rest tuple.
    let source = "functio bad(iuncta<gx: numerus> pair) → signatus { sit {gx, ceteri tail} ← pair redde tail[0] }";
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(load_pack("la"));
    let result = analyze_source_with_config(source, config);
    let error = result
        .diagnostics
        .iter()
        .find(|d| d.diagnostic_id == Some(DiagnosticId::TupleIndexOutOfBounds))
        .unwrap_or_else(|| panic!("{:?}", result.diagnostics));
    let mut diagnostic = Diagnostic::from_id_bridged(DiagnosticId::TupleIndexOutOfBounds);
    for arg in &error.args {
        diagnostic = diagnostic.with_arg(arg.name, arg.value.clone());
    }
    let text = load_pack("en")
        .render_diagnostic_text(&diagnostic)
        .unwrap()
        .unwrap();
    assert_eq!(text.message, "tuple index 0 out of bounds for arity 0");
    assert_eq!(
        text.help.as_deref(),
        Some("maximum valid tuple index: none")
    );
    let latin = load_pack("la")
        .render_diagnostic_text(&diagnostic)
        .unwrap()
        .unwrap();
    assert_eq!(
        latin.help.as_deref(),
        Some("index validus maximus tupli: none")
    );
    let hebrew = load_pack("he")
        .render_diagnostic_text(&diagnostic)
        .unwrap()
        .unwrap();
    assert_eq!(
        hebrew.help.as_deref(),
        Some("האינדקס התקף המרבי של הטופל: none")
    );
}

#[test]
fn static_size_diagnostic_interpolates_size_param() {
    for (locale, word) in [("en", "size"), ("la", "magnitudo")] {
        let pack = radix_semantic::locale::LocalePack::from_toml_path(
            radix_semantic::locale::workspace_locale_pack_path(locale),
        )
        .unwrap();
        let diagnostic = radix_diagnostics::Diagnostic::from_id_bridged(
            radix_diagnostics::DiagnosticId::SizeStaticRequiresLiteral,
        )
        .with_arg("size_param", word);
        let rendered = pack.render_diagnostic_text(&diagnostic).unwrap().unwrap();
        assert!(rendered.message.contains(&format!("`{word}`")));
        assert!(!rendered.message.contains("{size_param}"));
    }
}
