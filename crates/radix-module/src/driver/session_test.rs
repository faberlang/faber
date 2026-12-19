//! Tests for `Config` defaults, builder methods, and `Session` wrapping.
//!
//! Contract: `Session::re_wrap` replaces per-module config while preserving run-scoped memo identity.

use super::{
    CapLevel, Config, DiagnosticLevel, DiagnosticPolicy, DiagnosticRule, DiagnosticSelector, Session,
    is_known_diagnostic_selector,
};
use crate::codegen::Target;
use crate::diagnostics::{Diagnostic, DiagnosticGroups, DiagnosticId, Edition, Severity, deprecation_outcome};
use std::path::PathBuf;

#[test]
fn config_default_values_are_stable() {
    let config = Config::default();

    assert_eq!(config.target, Target::HirRust);
    assert!(config.emit_comments);
    assert!(config.diagnostic_policy.is_default());
    // The default config discovers the workspace language-pack tree so
    // frontmatter-locale sources can load their reader packs without every
    // caller reaching for `with_dev_locale_root()`.
    let expected = crate::locale::workspace_locale_root();
    assert_eq!(
        config.locale_root,
        expected.is_dir().then_some(expected),
        "default config should discover the workspace language packs when present"
    );
    assert!(config.locale_pack.is_none());
}

#[test]
fn config_builders_apply_expected_fields() {
    let locale_root = PathBuf::from("/tmp/locale");
    let library_home = PathBuf::from("/tmp/libs");
    let config = Config::new()
        .with_target(Target::HirTypeScript)
        .with_locale_root(locale_root.clone())
        .with_library_home(library_home.clone())
        .with_diagnostic_policy(
            DiagnosticPolicy::deny_warnings().with_deny(DiagnosticId::WarnUnusedVariable001.code()),
        );

    assert_eq!(config.target, Target::HirTypeScript);
    assert_eq!(config.locale_root, Some(locale_root));
    assert_eq!(config.library_home, Some(library_home));
    assert!(config.diagnostic_policy.deny_warnings);
    assert_eq!(
        config.diagnostic_policy.rules,
        vec![DiagnosticRule::deny(DiagnosticId::WarnUnusedVariable001.code())]
    );
}

#[test]
fn config_builder_accepts_locale_pack() {
    let pack = crate::locale::LocalePack::from_toml_str(
        r#"
[pack]
id = "zh-Hans"
fallback = ["la"]

[keywords]
functio = "函数"

[llm]
system_prompt_snippet = "emit Chinese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.zh-Hans.fab"]
"#,
    )
    .expect("pack should validate");
    let config = Config::new().with_locale_pack(pack);

    assert_eq!(
        config
            .locale_pack
            .as_ref()
            .map(|pack| pack.metadata.id.as_str()),
        Some("zh-Hans")
    );
}

#[test]
fn session_wraps_config() {
    let config = Config::default().with_target(Target::HirTypeScript);
    let session = Session::new(config);

    assert_eq!(session.config.target, Target::HirTypeScript);
}

#[test]
fn session_re_wrap_shares_run_memos_but_new_sessions_do_not() {
    let session = Session::new(Config::default());
    let wrapped = session.re_wrap(Config::default().with_target(Target::HirTypeScript));
    let independent = Session::new(Config::default());

    assert!(std::rc::Rc::ptr_eq(
        &session.memos.import_targets,
        &wrapped.memos.import_targets
    ));
    assert!(std::rc::Rc::ptr_eq(
        &session.memos.provider_units,
        &wrapped.memos.provider_units
    ));
    assert!(std::rc::Rc::ptr_eq(
        &session.memos.namespace_parses,
        &wrapped.memos.namespace_parses
    ));
    assert!(std::rc::Rc::ptr_eq(&session.memos.package_roots, &wrapped.memos.package_roots));
    assert!(!std::rc::Rc::ptr_eq(
        &session.memos.import_targets,
        &independent.memos.import_targets
    ));
    assert_eq!(wrapped.config.target, Target::HirTypeScript);
}

#[test]
fn diagnostic_policy_default_preserves_severities() {
    let policy = DiagnosticPolicy::default();
    let warning = Diagnostic::warning("unused").with_id(DiagnosticId::WarnUnusedVariable001);
    let error = Diagnostic::error("bad").with_id(DiagnosticId::UnknownIdentifier);
    let info = Diagnostic::new(Severity::Info, "advisory").with_id(DiagnosticId::ImportBindingRetired);

    assert_eq!(policy.resolve_severity(&warning), Some(Severity::Warning));
    assert_eq!(policy.resolve_severity(&error), Some(Severity::Error));
    assert_eq!(policy.resolve_severity(&info), Some(Severity::Info));
}

#[test]
fn diagnostic_policy_deny_warnings_promotes_warnings_only_and_leaves_soft_deprecation_info() {
    let policy = DiagnosticPolicy::deny_warnings();
    let warning = Diagnostic::warning("unused").with_id(DiagnosticId::WarnUnusedVariable001);
    let uncoded_warning = Diagnostic::warning("uncoded");
    let soft_deprecation =
        Diagnostic::new(Severity::Info, "deprecated import binding").with_id(DiagnosticId::ImportBindingRetired);
    let legacy_warning_deprecation = Diagnostic::warning("deprecated io form").with_id(DiagnosticId::IoFormDeprecated);
    let hard_error = Diagnostic::error("hard error").with_id(DiagnosticId::UnknownIdentifier);

    assert_eq!(policy.resolve_severity(&warning), Some(Severity::Error));
    assert_eq!(policy.resolve_severity(&uncoded_warning), Some(Severity::Error));
    // prior work ruling: --deny-warnings must NOT promote soft deprecations (they default to Info).
    assert_eq!(policy.resolve_severity(&soft_deprecation), Some(Severity::Info));
    assert_eq!(policy.resolve_severity(&legacy_warning_deprecation), Some(Severity::Info));
    assert_eq!(policy.resolve_severity(&hard_error), Some(Severity::Error));
}

#[test]
fn diagnostic_policy_deny_deprecated_promotes_deprecated_info_and_warnings_only() {
    let policy = DiagnosticPolicy::deny_deprecated();
    let soft_deprecation =
        Diagnostic::new(Severity::Info, "deprecated io form").with_code(DiagnosticId::IoFormDeprecated.code());
    let warning_deprecation =
        Diagnostic::warning("deprecated import binding").with_code(DiagnosticId::ImportBindingRetired.code());
    let ordinary_warning = Diagnostic::warning("unused").with_id(DiagnosticId::WarnUnusedVariable001);
    let ordinary_info = Diagnostic::new(Severity::Info, "plain info note");

    assert_eq!(policy.resolve_severity(&soft_deprecation), Some(Severity::Error));
    assert_eq!(policy.resolve_severity(&warning_deprecation), Some(Severity::Error));
    assert_eq!(policy.resolve_severity(&ordinary_warning), Some(Severity::Warning));
    assert_eq!(policy.resolve_severity(&ordinary_info), Some(Severity::Info));
}

#[test]
fn diagnostic_policy_tri_state_rules_support_flat_codes_and_groups() {
    let flat_code = DiagnosticId::ImportBindingRetired.code();
    let perf_code = DiagnosticId::UnprovenKernelIndex.code();
    let style_code = DiagnosticId::WarnPreferStringTemplate.code();

    let deprecated_info = Diagnostic::new(Severity::Info, "deprecated").with_code(flat_code);
    let perf_warning = Diagnostic::warning("perf").with_code(perf_code);
    let style_warning = Diagnostic::warning("style").with_code(style_code);

    // Group rules apply to both Info and Warning.
    let policy = DiagnosticPolicy::default()
        .with_warn("deprecated")
        .with_deny("perf")
        .with_allow("style");
    assert_eq!(policy.resolve_severity(&deprecated_info), Some(Severity::Warning));
    assert_eq!(policy.resolve_severity(&perf_warning), Some(Severity::Error));
    assert_eq!(policy.resolve_severity(&style_warning), None);

    // Explicit flat-code Allow overrides --deny-deprecated and --deny-warnings.
    let override_policy = DiagnosticPolicy::deny_deprecated()
        .with_deny_warnings()
        .with_allow(flat_code)
        .with_allow(perf_code);
    assert_eq!(override_policy.resolve_severity(&deprecated_info), None);
    assert_eq!(override_policy.resolve_severity(&perf_warning), None);
    assert_eq!(override_policy.resolve_severity(&style_warning), Some(Severity::Error));
}

#[test]
fn diagnostic_policy_selector_validation_rejects_legacy_issue_slugs() {
    assert_eq!(
        DiagnosticSelector::parse_known("deprecated"),
        Some(DiagnosticSelector::Group(DiagnosticGroups::DEPRECATED))
    );
    assert_eq!(
        DiagnosticSelector::parse_known("future-incompat"),
        Some(DiagnosticSelector::Group(DiagnosticGroups::FUTURE_INCOMPAT))
    );
    assert_eq!(
        DiagnosticSelector::parse_known("perf"),
        Some(DiagnosticSelector::Group(DiagnosticGroups::PERF))
    );
    assert_eq!(
        DiagnosticSelector::parse_known("style"),
        Some(DiagnosticSelector::Group(DiagnosticGroups::STYLE))
    );
    assert_eq!(
        DiagnosticSelector::parse_known("all"),
        Some(DiagnosticSelector::Group(DiagnosticGroups::ALL))
    );
    assert!(is_known_diagnostic_selector(DiagnosticId::ImportBindingRetired.code()));
    assert!(!is_known_diagnostic_selector("WARN001:unused_variable"));
    assert!(!is_known_diagnostic_selector("SEM001:type_mismatch"));
    assert!(!is_known_diagnostic_selector("nonexistent-group"));
    assert!(!is_known_diagnostic_selector(""));
    assert_eq!(DiagnosticLevel::parse("allow"), Some(DiagnosticLevel::Allow));
    assert_eq!(DiagnosticLevel::parse("warn"), Some(DiagnosticLevel::Warn));
    assert_eq!(DiagnosticLevel::parse("deny"), Some(DiagnosticLevel::Deny));
    assert_eq!(DiagnosticLevel::parse("error"), None);
}

#[test]
fn diagnostic_policy_hard_errors_and_edition_retired_diagnostics_are_unsuppressible() {
    let spec = DiagnosticId::ImportBindingRetired
        .deprecation()
        .expect("ImportBindingRetired carries DeprecationSpec");
    assert_eq!(
        deprecation_outcome(spec, Edition::Hyginus),
        crate::diagnostics::DeprecationOutcome::Error
    );

    let retired_error = Diagnostic::error("retired in hyginus").with_code(DiagnosticId::ImportBindingRetired.code());
    let hard_error = Diagnostic::error("type mismatch").with_id(DiagnosticId::UnknownIdentifier);

    let allow_all = DiagnosticPolicy::default()
        .with_allow("all")
        .with_allow("deprecated")
        .with_allow(DiagnosticId::ImportBindingRetired.code());
    assert_eq!(allow_all.resolve_severity(&retired_error), Some(Severity::Error));
    assert_eq!(allow_all.resolve_severity(&hard_error), Some(Severity::Error));

    let capped_allow = DiagnosticPolicy::capped(CapLevel::Allow);
    assert_eq!(capped_allow.resolve_severity(&retired_error), Some(Severity::Error));
    assert_eq!(capped_allow.resolve_severity(&hard_error), Some(Severity::Error));

    let capped_warn = DiagnosticPolicy::capped(CapLevel::Warn);
    assert_eq!(capped_warn.resolve_severity(&retired_error), Some(Severity::Error));
    assert_eq!(capped_warn.resolve_severity(&hard_error), Some(Severity::Error));
}

#[test]
fn diagnostic_policy_cli_overrides_manifest_layer() {
    let manifest = DiagnosticPolicy::default()
        .with_deny("deprecated")
        .with_allow("perf");
    let cli = DiagnosticPolicy::default()
        .with_allow("deprecated")
        .with_deny("perf");
    let merged = manifest.with_overrides(&cli);

    let deprecated_info =
        Diagnostic::new(Severity::Info, "deprecated").with_code(DiagnosticId::ImportBindingRetired.code());
    let perf_warning = Diagnostic::warning("perf").with_code(DiagnosticId::UnprovenKernelIndex.code());

    assert_eq!(merged.resolve_severity(&deprecated_info), None);
    assert_eq!(merged.resolve_severity(&perf_warning), Some(Severity::Error));

    // CLI --deny-deprecated overrides manifest `deprecated = "allow"`.
    let manifest_allow = DiagnosticPolicy::default().with_allow("deprecated");
    let cli_deny_dep = DiagnosticPolicy::deny_deprecated();
    let merged_dep = manifest_allow.with_overrides(&cli_deny_dep);
    assert_eq!(merged_dep.resolve_severity(&deprecated_info), Some(Severity::Error));

    // CLI --deny-warnings overrides manifest `style = "allow"`, while preserving explicit
    // CLI `--allow WARN018` exceptions and keeping soft deprecations at Info.
    let manifest_allow_style = DiagnosticPolicy::default().with_allow("style");
    let cli_deny_warnings = DiagnosticPolicy::deny_warnings();
    let merged_deny_warn = manifest_allow_style.with_overrides(&cli_deny_warnings);
    let warn018 = Diagnostic::warning("prefer template").with_id(DiagnosticId::WarnPreferStringTemplate018);
    let warn030 = Diagnostic::warning("leading underscore").with_id(DiagnosticId::LeadingUnderscore);
    assert_eq!(merged_deny_warn.resolve_severity(&warn018), Some(Severity::Error));
    assert_eq!(merged_deny_warn.resolve_severity(&warn030), Some(Severity::Error));
    assert_eq!(merged_deny_warn.resolve_severity(&deprecated_info), Some(Severity::Info));

    let cli_with_exception =
        DiagnosticPolicy::deny_warnings().with_allow(DiagnosticId::WarnPreferStringTemplate018.code());
    let merged_exception = manifest_allow_style.with_overrides(&cli_with_exception);
    assert_eq!(merged_exception.resolve_severity(&warn018), None);
    assert_eq!(merged_exception.resolve_severity(&warn030), Some(Severity::Error));
}

#[test]
fn header_comment_policy_group_isolation() {
    let w0070 = Diagnostic::warning("large header").with_id(DiagnosticId::LargeHeaderComment);
    let w0071 = Diagnostic::warning("license comment").with_id(DiagnosticId::LicenseComment);

    let allow_style = DiagnosticPolicy::default().with_allow("style");
    assert_eq!(allow_style.resolve_severity(&w0070), None);
    assert_eq!(allow_style.resolve_severity(&w0071), Some(Severity::Warning));

    let allow_w0071 = DiagnosticPolicy::default().with_allow(DiagnosticId::LicenseComment.code());
    assert_eq!(allow_w0071.resolve_severity(&w0071), None);
    assert_eq!(allow_w0071.resolve_severity(&w0070), Some(Severity::Warning));
}
