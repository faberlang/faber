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

/// Pre-existing scaffold-only diagnostic codes registered in `DIAGNOSTIC_CODES`
/// that do not yet carry a dedicated `locale/en/pack.toml` row. Ratcheted:
/// adding an English row for any code here requires removing it from this list.
const EN_PACK_SCAFFOLD_ONLY_CODES: &[&str] = &[
    "E0001", "E0028", "E0029", "E0030", "E0031", "E0032", "E0033", "E0034", "E0035", "E0036", "E0037", "E0038",
    "E0039", "E0040", "E0041", "E0042", "E0043", "E0044", "E0045", "E0046", "E0047", "E0048", "E0049", "E0050",
    "E0055", "E0056", "E0057", "E0058", "E0059", "E0060", "E0061", "E0086", "E0451", "E0452", "E0453", "E0454",
    "E0455", "E0456", "E0457", "E0458", "E0459", "E0460", "E0461", "E0462", "E0463", "E0464", "E0465", "E0466",
    "E0467", "E0468", "E1667", "E1668", "E1669", "E1670", "E1671", "E1672", "E1673", "E1674", "E1675", "E1676",
    "E1677", "E1678", "E1679", "E1680", "E1681", "E1682", "E1683", "E1684", "E1685", "E1686", "E1687", "E1688",
    "E1689", "E1690", "E1691", "E1692", "E1693", "E1694", "E1695", "E1696", "E1697", "E1698", "E1699", "E1700",
    "E1701", "E1702", "E1703", "E1704", "E1705", "E1706", "E1709", "E1710", "E1711", "E1712", "E1713", "E1714",
    "E1715", "E1716", "E1717", "E1725", "E1731", "E1732", "E1733", "E1734", "E1735", "E1736", "E1737", "E1739",
    "E1740", "E1742", "E1743", "E1744", "E1745", "E1746", "E1747", "E1748", "E1749", "E1750", "E1751", "E1752",
    "E1753", "E1754", "E1755", "E1756", "E1757", "E1758", "E1759", "E1760", "E1761", "E1762", "E1763", "E1764",
    "E1775", "E1776", "E1777", "E1778", "E1779", "E1780", "E1781", "E1782", "E1783", "E1784", "E1785", "E1786",
    "E1787", "W0004", "W0005", "W0006", "W0007",
];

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
        .filter(|entry| !EN_PACK_SCAFFOLD_ONLY_CODES.contains(&entry.code))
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

    let healed: Vec<&&str> = EN_PACK_SCAFFOLD_ONLY_CODES
        .iter()
        .filter(|code| diagnostics.contains_key(**code))
        .collect();
    assert!(
        healed.is_empty(),
        "remove healed codes from EN_PACK_SCAFFOLD_ONLY_CODES: {healed:?}"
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
