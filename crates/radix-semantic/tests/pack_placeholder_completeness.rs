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
use radix_semantic::locale::{LocalePack, installed_locale_registry};
use std::collections::BTreeSet;
use std::path::PathBuf;

/// Args supplied by the emit sites of a `DiagnosticId`, beyond keyword/type bindings.
const SUPPLIED: &[(DiagnosticId, &[&str])] = &[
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
    DiagnosticId::EngineRefused,
    DiagnosticId::EngineRefused002,
    DiagnosticId::BoundedBufferCapture,
    DiagnosticId::BoundedBufferNamedPlace,
    DiagnosticId::ExplicitValueNeedsMarker,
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
        "functio f() → int { return 1 }\n",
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
