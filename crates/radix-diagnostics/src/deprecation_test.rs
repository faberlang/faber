use crate::{
    DeprecationCategory, DeprecationLifecycle, DeprecationOutcome, DeprecationSpec,
    DiagnosticGroups, DiagnosticId, Edition, MigrationId, Severity, deprecation_lifecycle,
    deprecation_outcome,
};

#[test]
fn diagnostic_groups_bitset_operations_and_parsing() {
    assert!(DiagnosticGroups::NONE.is_empty());
    assert_eq!(DiagnosticGroups::NONE.bits(), 0);

    let combined = DiagnosticGroups::DEPRECATED | DiagnosticGroups::FUTURE_INCOMPAT;
    assert!(!combined.is_empty());
    assert!(combined.contains(DiagnosticGroups::DEPRECATED));
    assert!(combined.contains(DiagnosticGroups::FUTURE_INCOMPAT));
    assert!(!combined.contains(DiagnosticGroups::PERF));
    assert!(combined.intersects(DiagnosticGroups::DEPRECATED));
    assert!(!combined.intersects(DiagnosticGroups::STYLE));
    assert_eq!(
        combined & DiagnosticGroups::DEPRECATED,
        DiagnosticGroups::DEPRECATED
    );

    assert!(DiagnosticGroups::ALL.contains(DiagnosticGroups::DEPRECATED));
    assert!(DiagnosticGroups::ALL.contains(DiagnosticGroups::FUTURE_INCOMPAT));
    assert!(DiagnosticGroups::ALL.contains(DiagnosticGroups::PERF));
    assert!(DiagnosticGroups::ALL.contains(DiagnosticGroups::STYLE));

    assert_eq!(
        DiagnosticGroups::parse_group("deprecated"),
        Some(DiagnosticGroups::DEPRECATED)
    );
    assert_eq!(
        DiagnosticGroups::parse_group("future-incompat"),
        Some(DiagnosticGroups::FUTURE_INCOMPAT)
    );
    assert_eq!(
        DiagnosticGroups::parse_group("perf"),
        Some(DiagnosticGroups::PERF)
    );
    assert_eq!(
        DiagnosticGroups::parse_group("style"),
        Some(DiagnosticGroups::STYLE)
    );
    assert_eq!(
        DiagnosticGroups::parse_group("all"),
        Some(DiagnosticGroups::ALL)
    );
    for unknown in ["", "warnings", "Deprecated", "performance", "errors"] {
        assert_eq!(DiagnosticGroups::parse_group(unknown), None);
    }
}

#[test]
fn deprecation_outcome_and_lifecycle_cover_active_deprecated_retired_and_purged() {
    // Active (no DeprecationSpec attached).
    assert_eq!(
        deprecation_lifecycle(None, Edition::Balbus),
        DeprecationLifecycle::Active
    );
    assert_eq!(
        deprecation_lifecycle(None, Edition::Hyginus),
        DeprecationLifecycle::Active
    );

    // Indefinite soft deprecation (retired = None, purged = None).
    let soft_only = DeprecationSpec {
        diagnostic: DiagnosticId::IoFormDeprecated,
        category: DeprecationCategory::Syntax,
        since: "1.28",
        retired: None,
        purged: None,
        migration: None,
    };
    for &edition in Edition::ALL {
        assert_eq!(
            deprecation_outcome(&soft_only, edition),
            DeprecationOutcome::Info
        );
        assert_eq!(
            deprecation_outcome(&soft_only, edition).default_severity(),
            Severity::Info
        );
        assert!(deprecation_outcome(&soft_only, edition).is_suppressible());
        assert_eq!(
            deprecation_lifecycle(Some(&soft_only), edition),
            DeprecationLifecycle::Deprecated
        );
        assert!(!soft_only.is_purged_due(edition));
    }

    // Scheduled retirement at Hyginus (soft Info in Balbus -> hard unsuppressible Error in Hyginus).
    let retired_at_hyginus = DeprecationSpec {
        diagnostic: DiagnosticId::IoFormDeprecated,
        category: DeprecationCategory::Syntax,
        since: "1.28",
        retired: Some(Edition::Hyginus),
        purged: None,
        migration: Some(MigrationId("io-console-form")),
    };
    assert_eq!(
        deprecation_outcome(&retired_at_hyginus, Edition::Balbus),
        DeprecationOutcome::Info
    );
    assert_eq!(
        deprecation_lifecycle(Some(&retired_at_hyginus), Edition::Balbus),
        DeprecationLifecycle::Deprecated
    );
    assert_eq!(
        deprecation_outcome(&retired_at_hyginus, Edition::Hyginus),
        DeprecationOutcome::Error
    );
    assert_eq!(
        deprecation_outcome(&retired_at_hyginus, Edition::Hyginus).default_severity(),
        Severity::Error
    );
    assert!(!deprecation_outcome(&retired_at_hyginus, Edition::Hyginus).is_suppressible());
    assert_eq!(
        deprecation_lifecycle(Some(&retired_at_hyginus), Edition::Hyginus),
        DeprecationLifecycle::Retired
    );
    assert!(!retired_at_hyginus.is_purged_due(Edition::Hyginus));
    assert_eq!(
        retired_at_hyginus.migration.map(MigrationId::as_str),
        Some("io-console-form")
    );
    assert_eq!(
        retired_at_hyginus
            .migration
            .map(|id| id.to_string())
            .as_deref(),
        Some("io-console-form")
    );

    // Purged transition: retired in Balbus, purged in Hyginus.
    let purged_at_hyginus = DeprecationSpec {
        diagnostic: DiagnosticId::ImportBindingRetired,
        category: DeprecationCategory::Syntax,
        since: "1.20",
        retired: Some(Edition::Balbus),
        purged: Some(Edition::Hyginus),
        migration: None,
    };
    assert_eq!(
        deprecation_lifecycle(Some(&purged_at_hyginus), Edition::Balbus),
        DeprecationLifecycle::Retired
    );
    assert!(!purged_at_hyginus.is_purged_due(Edition::Balbus));
    assert_eq!(
        deprecation_lifecycle(Some(&purged_at_hyginus), Edition::Hyginus),
        DeprecationLifecycle::Purged
    );
    assert!(purged_at_hyginus.is_purged_due(Edition::Hyginus));
    assert_eq!(
        deprecation_outcome(&purged_at_hyginus, Edition::Hyginus),
        DeprecationOutcome::Error
    );
}
