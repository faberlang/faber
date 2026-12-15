//! Completeness gate for issue keys selected by the syntax and semantic
//! diagnostic catalogs.
//!
//! The catalog renderers use exhaustive matches over issue strings rather
//! than a separate issue registry. This test reads those match patterns and
//! checks that the English and Latin packs own each selected issue key. The
//! source catalogs are included so adding a new match arm without a pack row
//! fails the gate. Selected translated packs must also own the base and issue
//! message/help fields for the newer diagnostic families below.

use super::{LocalePack, installed_locale_registry};
use radix_diagnostics::{DiagnosticArg, DiagnosticId};
use radix_semantic::catalog_semantic::semantic_help;
use radix_semantic::error::SemanticErrorKind;

/// Defined flat diagnostic IDs that every translated locale pack must own directly.
const REQUESTED_DIAGNOSTIC_IDS: &[DiagnosticId] = &[
    DiagnosticId::BuiltinWordShadowed,
    DiagnosticId::ClosableInCycle,
    DiagnosticId::ComplexityBudgetExceeded,
    DiagnosticId::ConditionalNested,
    DiagnosticId::ConditionalQuestionColonRemoved,
    DiagnosticId::ConditionalSicRemoved,
    DiagnosticId::ConditionalUngrouped,
    DiagnosticId::ComptimeCapturesLocal,
    DiagnosticId::ComptimeFailed,
    DiagnosticId::ComptimeForbidden,
    DiagnosticId::ComptimeImportUnavailable,
    DiagnosticId::ComptimeNoResult,
    DiagnosticId::ComptimeOutsideConstant,
    DiagnosticId::ComptimeResultNotLiteral,
    DiagnosticId::ComptimeStepLimit,
    DiagnosticId::ComptimeTypeParameter,
    DiagnosticId::ComptimeUnsupported,
    DiagnosticId::ConstantArithmeticOverflow,
    DiagnosticId::ConstantDeferred,
    DiagnosticId::ConstantDependency,
    DiagnosticId::ConstantDivisionByZero,
    DiagnosticId::ConstantInitializerNotConstant,
    DiagnosticId::CoverageUnchecked,
    DiagnosticId::EmbedFileMissing,
    DiagnosticId::EmbedFileUnreadable,
    DiagnosticId::EmbedInvalidUtf8,
    DiagnosticId::EmbedNoSourceRoot,
    DiagnosticId::EmbedOutsideConstant,
    DiagnosticId::EmbedPathAbsolute,
    DiagnosticId::EmbedPathEscapesPackage,
    DiagnosticId::EmbedTypeInvalid,
    DiagnosticId::EmbedTypeRequired,
    DiagnosticId::ImportBindingRetired,
    DiagnosticId::InvalidId,
    DiagnosticId::IoFormDeprecated,
    DiagnosticId::KernelUntypedIntLiteral,
    DiagnosticId::LeadingUnderscore,
    DiagnosticId::LoadFailed,
    DiagnosticId::MemberInternalCall,
    DiagnosticId::MemberInternalConstruct,
    DiagnosticId::MemberInternalRead,
    DiagnosticId::MemberInternalWrite,
    DiagnosticId::MemberPrivateCall,
    DiagnosticId::MemberPrivateConstruct,
    DiagnosticId::MemberPrivateRead,
    DiagnosticId::MemberPrivateWrite,
    DiagnosticId::MutLocal,
    DiagnosticId::NarrowingAnnotationGuard,
    DiagnosticId::NoRoot,
    DiagnosticId::NotAString,
    DiagnosticId::OutsideRoot,
    DiagnosticId::RedundantMemberPublic,
    DiagnosticId::StaticInitializerInvalid,
    DiagnosticId::TopLevelBinding,
    DiagnosticId::UnboundedStringIndex,
    DiagnosticId::UnionMemberVisibilityDiffers,
    DiagnosticId::UnprovenKernelIndex,
    DiagnosticId::Unresolved,
    DiagnosticId::ValueLiteralShadowing,
    DiagnosticId::WarnBatchHostSync,
    DiagnosticId::WarnBatchHostSync038,
    DiagnosticId::WarnEmptyMarkerShadowing,
    DiagnosticId::WarnEmptyMarkerShadowing021,
    DiagnosticId::WarnPositionalLaneParam,
    DiagnosticId::WarnPositionalLaneParam032,
    DiagnosticId::WarnPreferStringTemplate,
    DiagnosticId::WarnPreferStringTemplate018,
    DiagnosticId::WarnTypeTestMemberAbsent,
    DiagnosticId::WarnTypeTestMemberAbsent023,
    DiagnosticId::WarnUnionMethodSignatureShadowed,
    DiagnosticId::WarnUnionMethodSignatureShadowed026,
    DiagnosticId::WarnUnionNoCommonMembers,
    DiagnosticId::WarnUnionNoCommonMembers025,
];

fn owned_installed_pack(locale: &str) -> LocalePack {
    let path = crate::locale::workspace_locale_pack_path(locale);
    let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read installed {locale} pack: {err:?}"));
    LocalePack::from_toml_str(&source)
        .unwrap_or_else(|err| panic!("installed {locale} pack should parse owned rows: {err:?}"))
}

#[test]
fn en_and_la_cover_every_registered_diagnostic_code_consistently() {
    let en = owned_installed_pack("en");
    let la = owned_installed_pack("la");
    let la_missing: Vec<&'static str> = radix_diagnostics::DIAGNOSTIC_CODES
        .iter()
        .filter(|entry| !la.diagnostics.contains_key(entry.code))
        .map(|entry| entry.code)
        .collect();
    assert!(
        la_missing.is_empty(),
        "la pack has no row for registered flat codes: {la_missing:?}"
    );
    let en_not_in_la: Vec<&String> = en
        .diagnostics
        .keys()
        .filter(|code| !la.diagnostics.contains_key(*code))
        .collect();
    assert!(
        en_not_in_la.is_empty(),
        "la must cover every diagnostic code en carries: {en_not_in_la:?}"
    );
}

#[test]
fn gas001_is_a_catalogued_diagnostic_code() {
    assert!(
        radix_semantic::all_diagnostic_specs()
            .iter()
            .any(|spec| spec.code == "GAS001"),
        "GAS001 must be included in the diagnostic catalog"
    );

    const GAS001_IDS: &[DiagnosticId] = &[
        DiagnosticId::GenericAirInstanceProviderMissing,
        DiagnosticId::GenericAirLibraryImportMissing,
    ];
    for locale in ["en", "la"] {
        let path = crate::locale::workspace_locale_pack_path(locale);
        let source =
            std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read installed {locale} pack: {err:?}"));
        let pack: toml::Value = toml::from_str(&source)
            .unwrap_or_else(|err| panic!("installed {locale} pack should be valid TOML: {err:?}"));
        for &id in GAS001_IDS {
            let flat_code = id.code();
            let row = pack
                .get("diagnostics")
                .and_then(|diagnostics| diagnostics.get(flat_code))
                .unwrap_or_else(|| panic!("{locale} needs diagnostics.{flat_code} ({id:?})"));
            for field in ["message", "help"] {
                assert!(
                    row.get(field)
                        .and_then(toml::Value::as_str)
                        .is_some_and(|text| !text.trim().is_empty()),
                    "{locale} {flat_code} ({id:?}) needs a nonempty {field}"
                );
            }
        }
    }
}

fn installed_row_has_message_and_help(locale: &str, id: DiagnosticId) -> bool {
    let path = crate::locale::workspace_locale_pack_path(locale);
    let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read installed {locale} pack: {err:?}"));
    let pack: toml::Value =
        toml::from_str(&source).unwrap_or_else(|err| panic!("installed {locale} pack should be valid TOML: {err:?}"));
    pack.get("diagnostics")
        .and_then(|d| d.get(id.code()))
        .is_some_and(|row| row.get("message").is_some() && row.get("help").is_some())
}

#[test]
fn sem008_comment_and_callable_posture_rows_exist_in_every_installed_pack() {
    const SEM008_IDS: &[DiagnosticId] = &[DiagnosticId::CallablePostureConflict, DiagnosticId::CommentWithoutOwner];
    for locale in installed_locale_registry().all_ids() {
        let pack = owned_installed_pack(locale);
        for &id in SEM008_IDS {
            let flat_code = id.code();
            assert!(
                pack.diagnostics.contains_key(flat_code),
                "{locale} is missing {flat_code} ({id:?})"
            );
            assert!(
                installed_row_has_message_and_help(locale, id),
                "{locale} {flat_code} ({id:?}) needs message and help fields"
            );
        }
    }
}

#[test]
fn en_pack_has_base_message_for_every_catalogued_diagnostic_code() {
    let path = crate::locale::workspace_locale_pack_path("en");
    let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read installed en pack: {err:?}"));
    let en: toml::Value =
        toml::from_str(&source).unwrap_or_else(|err| panic!("installed en pack should be valid TOML: {err:?}"));
    let diagnostics = en
        .get("diagnostics")
        .and_then(toml::Value::as_table)
        .expect("en pack has diagnostics table");

    let missing: Vec<&'static str> = radix_diagnostics::DIAGNOSTIC_CODES
        .iter()
        .filter(|entry| {
            diagnostics
                .get(entry.code)
                .and_then(|row| row.get("message"))
                .and_then(toml::Value::as_str)
                .is_none_or(|message| message.trim().is_empty())
        })
        .map(|entry| entry.code)
        .collect();
    assert!(
        missing.is_empty(),
        "English pack needs nonempty messages for registered diagnostic codes: {}",
        missing.join(", ")
    );
}

#[test]
fn locale_pack_completeness_translated_packs_own_requested_diagnostic_rows() {
    let en = owned_installed_pack("en");
    let requested_flat_codes: Vec<&'static str> = REQUESTED_DIAGNOSTIC_IDS
        .iter()
        .map(|id| id.code())
        .filter(|code| en.diagnostics.contains_key(*code))
        .collect();
    assert!(!requested_flat_codes.is_empty());
    // Inspect every raw installed document: parsing LocalePack permits implicit
    // parents, and loading with fallbacks would hide missing translated rows.
    for locale in installed_locale_registry().all_ids() {
        let path = crate::locale::workspace_locale_pack_path(locale);
        let source =
            std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read installed {locale} pack: {err:?}"));
        let pack: toml::Value = toml::from_str(&source)
            .unwrap_or_else(|err| panic!("installed {locale} pack should be valid TOML: {err:?}"));
        for &code in &requested_flat_codes {
            let row = pack
                .get("diagnostics")
                .and_then(|diagnostics| diagnostics.get(code))
                .unwrap_or_else(|| panic!("{locale} needs its own {code} row"));
            for field in ["message", "help"] {
                assert!(
                    row.get(field)
                        .and_then(toml::Value::as_str)
                        .is_some_and(|text| !text.trim().is_empty()),
                    "{locale} {code} needs its own nonempty {field} field"
                );
            }
        }
    }
}

fn installed_cell(locale: &str, id: DiagnosticId, field: &str) -> String {
    let path = crate::locale::workspace_locale_pack_path(locale);
    let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read installed {locale} pack: {err:?}"));
    let pack: toml::Value =
        toml::from_str(&source).unwrap_or_else(|err| panic!("installed {locale} pack should be valid TOML: {err:?}"));
    let flat_code = id.code();
    pack.get("diagnostics")
        .and_then(|diagnostics| diagnostics.get(flat_code))
        .and_then(|row| row.get(field))
        .and_then(toml::Value::as_str)
        .unwrap_or_else(|| panic!("{locale} {flat_code} ({id:?}).{field} must be a string cell"))
        .to_owned()
}

#[test]
fn no_installed_pack_string_uses_retired_width_generic_forms() {
    for locale in installed_locale_registry().all_ids() {
        let path = crate::locale::workspace_locale_pack_path(locale);
        let source =
            std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read installed {locale} pack: {err:?}"));
        for form in ["numerus<", "int<", "float<", "fractus<"] {
            assert!(
                !source.contains(form),
                "{locale} pack must not contain the retired width form {form}"
            );
        }
    }
}

#[test]
fn en_via_bits_retired_help_equals_the_catalog_help() {
    let catalog = semantic_help(
        SemanticErrorKind::ConversionInvalid,
        &[DiagnosticArg::new("issue", "conversio_via_bits_retired")],
    )
    .expect("catalog carries help for conversio_via_bits_retired");
    assert_eq!(installed_cell("en", DiagnosticId::ConversionViaBitsRetired, "help"), catalog);
}

#[test]
fn sem011_rope_issue_rows_exist_and_render_in_every_installed_pack() {
    const ROPE_IDS: &[DiagnosticId] = &[
        DiagnosticId::RopeDimRequired,
        DiagnosticId::RopeGenericArity,
        DiagnosticId::RopeValueArity,
    ];

    for locale in installed_locale_registry().all_ids() {
        let pack = owned_installed_pack(locale);
        for &id in ROPE_IDS {
            let flat_code = id.code();
            assert!(
                pack.diagnostics.contains_key(flat_code),
                "{locale} is missing {flat_code} ({id:?})"
            );
            assert!(
                !installed_cell(locale, id, "message").trim().is_empty(),
                "{locale} {flat_code} ({id:?}) needs a nonempty message"
            );
            assert!(
                !installed_cell(locale, id, "help").trim().is_empty(),
                "{locale} {flat_code} ({id:?}) needs a nonempty help"
            );

            let diagnostic = radix_diagnostics::Diagnostic::from_id(id, "placeholder")
                .with_phase(radix_diagnostics::DiagnosticPhase::Analysis);
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale} {flat_code} ({id:?}) failed to render: {err:?}"))
                .unwrap_or_else(|| panic!("{locale} {flat_code} ({id:?}) rendered None"));
            let radix_semantic::locale::RenderedDiagnosticText { message: rendered_body, help: rendered_hint } =
                rendered;
            assert!(
                !rendered_body.trim().is_empty() && !rendered_body.contains('{'),
                "{locale} {flat_code} ({id:?}) rendered invalid body: {rendered_body:?}"
            );
            let rendered_hint =
                rendered_hint.unwrap_or_else(|| panic!("{locale} {flat_code} ({id:?}) rendered no hint"));
            assert!(
                !rendered_hint.trim().is_empty() && !rendered_hint.contains('{'),
                "{locale} {flat_code} ({id:?}) rendered invalid hint: {rendered_hint:?}"
            );
        }
    }
}

#[test]
fn bounded_ref_view_store_diagnostic_renders_in_every_installed_pack() {
    for locale in installed_locale_registry().all_ids() {
        let pack = owned_installed_pack(locale);
        let id = DiagnosticId::RefViewEscapeStore;
        assert!(!installed_cell(locale, id, "help").trim().is_empty());
        let template = installed_cell(locale, id, "message");
        assert!(template.contains("{?name| `|`}"), "{locale}: {template}");
        for name in [None, Some("bounded_view_probe")] {
            let mut diagnostic = radix_diagnostics::Diagnostic::from_id(id, "placeholder")
                .with_phase(radix_diagnostics::DiagnosticPhase::Analysis);
            if let Some(name) = name {
                diagnostic = diagnostic.with_arg("name", name);
            }
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale}: {err:?}"))
                .unwrap_or_else(|| panic!("{locale}: missing rendered diagnostic"));
            let radix_semantic::locale::RenderedDiagnosticText { message: rendered_body, help: rendered_hint } =
                rendered;
            assert!(!rendered_body.contains('{'), "{locale}: {rendered_body:?}");
            assert_eq!(
                rendered_body.contains("`bounded_view_probe`"),
                name.is_some(),
                "{locale}: {rendered_body:?}"
            );
            assert!(
                rendered_hint.is_some_and(|help| !help.trim().is_empty()),
                "{locale}: missing help"
            );
        }
    }
}

#[test]
fn locale_pack_completeness_dot_glyph_retired() {
    for locale in installed_locale_registry().all_ids() {
        let message = installed_cell(locale, DiagnosticId::DotGlyphRetired, "message");
        let help = installed_cell(locale, DiagnosticId::DotGlyphRetired, "help");
        for arg in ["{glyph}", "{replacement}"] {
            assert!(message.contains(arg), "{locale}: message lacks {arg}");
            assert!(help.contains(arg), "{locale}: help lacks {arg}");
        }
        for point in ["U+00B7", "U+22C5"] {
            assert!(help.contains(point), "{locale}: help lacks {point}");
        }
    }
}
