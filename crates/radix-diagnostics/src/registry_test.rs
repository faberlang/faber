use std::collections::{BTreeSet, HashSet};

use super::{
    DIAGNOSTIC_CODES, Diagnostic, DiagnosticId, RETIRED_DIAGNOSTIC_CODES, Severity,
    is_flat_diagnostic_code, is_retired_code, lookup_by_code,
};

fn parse_flat_code(code: &str) -> Option<(u8, u16)> {
    let bytes = code.as_bytes();
    if bytes.len() != 5 {
        return None;
    }
    let prefix = bytes[0];
    if !matches!(prefix, b'E' | b'W' | b'I') {
        return None;
    }
    if !bytes[1..].iter().all(u8::is_ascii_digit) {
        return None;
    }
    let number = code[1..].parse::<u16>().ok()?;
    if number == 0 {
        return None;
    }
    Some((prefix, number))
}

#[test]
fn every_entry_has_valid_code_format_matching_severity_and_sorted_order() {
    assert_ne!(DIAGNOSTIC_CODES.len(), 0);

    let mut seen_codes = HashSet::new();
    let mut seen_ids = HashSet::new();
    let mut prev_code: Option<&str> = None;

    for (index, entry) in DIAGNOSTIC_CODES.iter().enumerate() {
        let (prefix, _num) = parse_flat_code(entry.code)
            .unwrap_or_else(|| panic!("invalid flat diagnostic code {:?}", entry.code));
        let expected_severity = match prefix {
            b'E' => Severity::Error,
            b'W' => Severity::Warning,
            b'I' => Severity::Info,
            other => panic!("unexpected prefix byte {other}"),
        };
        assert_eq!(
            entry.severity, expected_severity,
            "prefix/severity mismatch on {}",
            entry.code
        );
        assert!(
            seen_codes.insert(entry.code),
            "duplicate diagnostic code {}",
            entry.code
        );
        assert!(
            seen_ids.insert(entry.id),
            "duplicate DiagnosticId {:?}",
            entry.id
        );
        assert_eq!(
            entry.id as usize, index,
            "enum discriminant must match DIAGNOSTIC_CODES index for {}",
            entry.code
        );
        if let Some(prev) = prev_code {
            assert!(
                prev < entry.code,
                "DIAGNOSTIC_CODES must be strictly sorted by code: {prev} >= {}",
                entry.code
            );
        }
        prev_code = Some(entry.code);
    }
}

#[test]
fn active_and_retired_codes_are_disjoint_and_gapless_per_prefix() {
    let mut seen_retired = HashSet::new();
    let mut nums_by_prefix: [BTreeSet<u16>; 3] =
        [BTreeSet::new(), BTreeSet::new(), BTreeSet::new()];

    let bucket = |prefix: u8| match prefix {
        b'E' => 0,
        b'W' => 1,
        b'I' => 2,
        other => panic!("unexpected prefix {other}"),
    };

    for entry in DIAGNOSTIC_CODES {
        let (prefix, num) = parse_flat_code(entry.code).expect("valid active code");
        assert!(
            !is_retired_code(entry.code),
            "active code {} must not also appear in RETIRED_DIAGNOSTIC_CODES",
            entry.code
        );
        assert!(nums_by_prefix[bucket(prefix)].insert(num));
    }

    for &retired in RETIRED_DIAGNOSTIC_CODES {
        let (prefix, num) =
            parse_flat_code(retired).unwrap_or_else(|| panic!("invalid retired code {retired:?}"));
        assert!(
            seen_retired.insert(retired),
            "duplicate retired code {retired}"
        );
        assert!(
            lookup_by_code(retired).is_none(),
            "retired code {retired} must not exist in DIAGNOSTIC_CODES"
        );
        assert!(nums_by_prefix[bucket(prefix)].insert(num));
    }

    for (label, nums) in [
        ("E", &nums_by_prefix[0]),
        ("W", &nums_by_prefix[1]),
        ("I", &nums_by_prefix[2]),
    ] {
        if let Some(&highest) = nums.iter().next_back() {
            assert_eq!(
                nums.len(),
                usize::from(highest),
                "prefix {label} has numbering gaps in 0001..={highest:04}"
            );
        }
    }
}

#[test]
fn lookup_and_id_accessors_round_trip_for_every_entry() {
    for entry in DIAGNOSTIC_CODES {
        assert_eq!(entry.id.entry(), entry);
        assert_eq!(entry.id.code(), entry.code);
        assert_eq!(entry.id.severity(), entry.severity);
        assert_eq!(entry.id.to_string(), entry.code);
        assert_eq!(lookup_by_code(entry.code), Some(entry));
        assert_eq!(DiagnosticId::from_code(entry.code), Some(entry.id));
    }

    for invalid in [
        "", "E0000", "E001", "E00001", "SEM010", "ERR001", "X0001", "E9999",
    ] {
        assert!(
            lookup_by_code(invalid).is_none(),
            "unexpected hit for {invalid:?}"
        );
        assert!(
            DiagnosticId::from_code(invalid).is_none(),
            "unexpected id for {invalid:?}"
        );
    }
}

#[test]
fn diagnostic_builders_attach_id_cleanly_without_breaking_legacy_fields() {
    let from_id = Diagnostic::from_id(DiagnosticId::KernelOrphanedAnnotation, "orphaned");
    assert_eq!(from_id.severity, Severity::Error);
    assert_eq!(from_id.code, Some("E0001"));
    assert_eq!(
        from_id.diagnostic_id(),
        Some(DiagnosticId::KernelOrphanedAnnotation)
    );

    let warn_from_id = Diagnostic::from_id(DiagnosticId::LocaleKeywordSuggestion, "suggestion");
    assert_eq!(warn_from_id.severity, Severity::Warning);
    assert_eq!(warn_from_id.code, Some("W0001"));
    assert_eq!(
        warn_from_id.diagnostic_id(),
        Some(DiagnosticId::LocaleKeywordSuggestion)
    );

    let info_from_id = Diagnostic::from_id(DiagnosticId::KernelSerializedOnDevice, "serialized");
    assert_eq!(info_from_id.severity, Severity::Info);
    assert_eq!(info_from_id.code, Some("I0001"));
    assert_eq!(
        info_from_id.diagnostic_id(),
        Some(DiagnosticId::KernelSerializedOnDevice)
    );

    // Additive bridge mode: `with_id` preserves legacy `code` and explicit `severity`.
    let bridged = Diagnostic::error("promoted warning")
        .with_code("WARN001")
        .with_id(DiagnosticId::LocaleKeywordSuggestion);
    assert_eq!(bridged.severity, Severity::Error);
    assert_eq!(bridged.code, Some("WARN001"));
    assert_eq!(
        bridged.diagnostic_id(),
        Some(DiagnosticId::LocaleKeywordSuggestion)
    );
}

#[test]
fn flat_code_predicate_and_lookup_key_omit_issue_suffix() {
    for valid in ["E0001", "E9999", "W0001", "W0065", "I0001", "I0007"] {
        assert!(is_flat_diagnostic_code(valid), "expected valid: {valid}");
    }
    for invalid in [
        "", "E0000", "W0000", "I0000", "E001", "E00001", "SEM010", "ERR001", "K0001", "e0001",
    ] {
        assert!(
            !is_flat_diagnostic_code(invalid),
            "expected invalid: {invalid}"
        );
    }

    // Flat codes never append `:issue` even if an `issue` arg is present.
    let flat_with_issue = Diagnostic::from_id(DiagnosticId::KernelOrphanedAnnotation, "orphaned")
        .with_arg("issue", "legacy_slug_ignored");
    assert_eq!(flat_with_issue.effective_code(), Some("E0001"));
    assert_eq!(flat_with_issue.lookup_key().as_deref(), Some("E0001"));
    assert_eq!(flat_with_issue.display_label().as_deref(), Some("E0001"));

    // A diagnostic carrying only `diagnostic_id` (no explicit `code`) still resolves its flat code.
    let id_only = Diagnostic::warning("hint").with_id(DiagnosticId::LocaleKeywordSuggestion);
    assert_eq!(id_only.code, None);
    assert_eq!(id_only.effective_code(), Some("W0001"));
    assert_eq!(id_only.lookup_key().as_deref(), Some("W0001"));

    // Lookup keys never append `:issue` even when an `issue` argument is attached.
    let with_issue = Diagnostic::error("envelope")
        .with_code("E0470")
        .with_arg("issue", "custom_reason");
    assert_eq!(with_issue.lookup_key().as_deref(), Some("E0470"));
}

#[test]
fn bridged_constructors_and_envelope_refinement_emit_flat_ids() {
    let diag = Diagnostic::from_id_bridged(DiagnosticId::UnknownIdentifier);
    assert_eq!(diag.diagnostic_id(), Some(DiagnosticId::UnknownIdentifier));
    assert_eq!(diag.severity, Severity::Error);
    assert_eq!(diag.code, Some(DiagnosticId::UnknownIdentifier.code()));
    assert_eq!(diag.issue(), None);
    assert_eq!(
        diag.display_label().as_deref(),
        Some(DiagnosticId::UnknownIdentifier.code())
    );

    let exact = Diagnostic::codegen_error("go bare conversion")
        .with_arg("issue", "go_bare_conversio_in_failable_context");
    assert_eq!(
        exact.diagnostic_id(),
        Some(DiagnosticId::GoBareConversionInFailableContext)
    );
    assert_eq!(
        exact.code,
        Some(DiagnosticId::GoBareConversionInFailableContext.code())
    );
    assert_eq!(exact.issue(), None);

    let not_yet = Diagnostic::codegen_error("python gap").with_arg("issue", "ad_not_yet");
    assert_eq!(
        not_yet.diagnostic_id(),
        Some(DiagnosticId::CodegenUnsupportedNotYet)
    );
    assert_eq!(
        not_yet.code,
        Some(DiagnosticId::CodegenUnsupportedNotYet.code())
    );
    assert_eq!(not_yet.issue(), Some("ad_not_yet"));

    let pkg = Diagnostic::from_id_bridged_with_message(
        DiagnosticId::PackageBuildFailed,
        "device out of memory",
    )
    .with_arg("issue", "E_DEVICE_OUT_OF_MEMORY");
    assert_eq!(pkg.diagnostic_id(), Some(DiagnosticId::DeviceOutOfMemory));
    assert_eq!(pkg.code, Some(DiagnosticId::DeviceOutOfMemory.code()));
    assert_eq!(pkg.issue(), None);

    let pkg_codegen = Diagnostic::from_id_bridged_with_message(
        DiagnosticId::PackageBuildFailed,
        "go bare conversion",
    )
    .with_arg("issue", "go_bare_conversio_in_failable_context");
    assert_eq!(
        pkg_codegen.diagnostic_id(),
        Some(DiagnosticId::GoBareConversionInFailableContext)
    );
    assert_eq!(
        pkg_codegen.code,
        Some(DiagnosticId::GoBareConversionInFailableContext.code())
    );
    assert_eq!(pkg_codegen.issue(), None);

    let io = Diagnostic::error("read failed").with_bridged_id(DiagnosticId::SourceReadFailed);
    assert_eq!(io.diagnostic_id(), Some(DiagnosticId::SourceReadFailed));
    assert_eq!(io.code, Some(DiagnosticId::SourceReadFailed.code()));
    assert_eq!(io.issue(), None);
}

#[test]
fn diagnostic_entries_carry_groups_and_coherent_deprecation_specs() {
    use super::{DEPRECATION_SPECS, DiagnosticGroups, Edition, diagnostics_in_group};

    // Every registered DeprecationSpec must be unique, non-empty `since`, have `retired < purged`
    // when both are set, satisfy the sunset ratchet (`Edition::LATEST < purged`), and attach to
    // its DiagnosticEntry with DEPRECATED (and FUTURE_INCOMPAT when `retired` is Some).
    let mut seen_deprecation_ids = HashSet::new();
    for spec in DEPRECATION_SPECS {
        assert!(
            seen_deprecation_ids.insert(spec.diagnostic),
            "duplicate DeprecationSpec for {:?}",
            spec.diagnostic
        );
        assert!(
            !spec.since.trim().is_empty(),
            "DeprecationSpec for {:?} must declare a non-empty `since` version",
            spec.diagnostic
        );
        if let (Some(retired), Some(purged)) = (spec.retired, spec.purged) {
            assert!(
                retired < purged,
                "DeprecationSpec for {:?} must satisfy retired ({retired}) < purged ({purged})",
                spec.diagnostic
            );
        }
        assert!(
            !spec.is_purged_due(Edition::LATEST),
            "sunset ratchet violated for {:?}: Edition::LATEST ({}) >= purged ({:?})",
            spec.diagnostic,
            Edition::LATEST,
            spec.purged
        );

        let entry = spec.diagnostic.entry();
        assert_eq!(entry.deprecation, Some(*spec));
        assert_eq!(spec.diagnostic.deprecation(), Some(spec));
        assert!(
            entry.groups.contains(DiagnosticGroups::DEPRECATED),
            "deprecated entry {} must belong to `deprecated` group",
            entry.code
        );
        if spec.retired.is_some() {
            assert!(
                entry.groups.contains(DiagnosticGroups::FUTURE_INCOMPAT),
                "retiring entry {} must belong to `future-incompat` group",
                entry.code
            );
        }
    }

    // Reverse check: every DiagnosticEntry with deprecation metadata points back to itself.
    for entry in DIAGNOSTIC_CODES {
        assert_eq!(entry.id.groups(), entry.groups);
        if let Some(spec) = entry.deprecation {
            assert_eq!(spec.diagnostic, entry.id);
            assert!(entry.groups.contains(DiagnosticGroups::DEPRECATED));
        }
    }

    // Perf warnings carry the `perf` group directly on DiagnosticEntry.
    let perf_ids: HashSet<DiagnosticId> = diagnostics_in_group(DiagnosticGroups::PERF)
        .map(|entry| entry.id)
        .collect();
    for expected_perf in [
        DiagnosticId::UnprovenKernelIndex,
        DiagnosticId::NarrowingAnnotationGuard,
        DiagnosticId::WarnBatchHostSync,
        DiagnosticId::WarnBatchHostSync038,
        DiagnosticId::StaticFactLostConversion,
        DiagnosticId::StaticFactDegradedLocal,
    ] {
        assert!(
            perf_ids.contains(&expected_perf),
            "{expected_perf:?} must be tagged with DiagnosticGroups::PERF"
        );
    }

    // Style warnings carry `style`, and deprecated diagnostics carry `deprecated`.
    assert!(
        DiagnosticId::RedundantValueEquality
            .groups()
            .contains(DiagnosticGroups::STYLE)
    );
    assert!(
        DiagnosticId::IoFormDeprecated
            .groups()
            .contains(DiagnosticGroups::DEPRECATED)
    );
    assert!(
        DiagnosticId::IoFormDeprecated
            .groups()
            .contains(DiagnosticGroups::FUTURE_INCOMPAT)
    );
    assert!(DiagnosticId::KernelOrphanedAnnotation.groups().is_empty());

    // `DiagnosticGroups::ALL` includes ungrouped warnings (such as `WarnUnusedVariable`) and
    // informational diagnostics, while excluding hard `Severity::Error` diagnostics.
    assert!(DiagnosticId::WarnUnusedVariable.groups().is_empty());
    let all_ids: HashSet<DiagnosticId> = diagnostics_in_group(DiagnosticGroups::ALL)
        .map(|entry| entry.id)
        .collect();
    assert!(
        all_ids.contains(&DiagnosticId::WarnUnusedVariable),
        "`all` group must include ungrouped warnings like WarnUnusedVariable"
    );
    assert!(
        all_ids.contains(&DiagnosticId::IoFormDeprecated),
        "`all` group must include grouped deprecated diagnostics"
    );
    assert!(
        all_ids.contains(&DiagnosticId::KernelSerializedOnDevice),
        "`all` group must include informational diagnostics"
    );
    assert!(
        !all_ids.contains(&DiagnosticId::KernelOrphanedAnnotation),
        "`all` group must not include hard Error diagnostics"
    );
}

#[test]
fn async_value_carrier_refines_package_error() {
    let diagnostic = Diagnostic::from_id_bridged_with_message(
        DiagnosticId::PackageBuildFailed,
        "MIR lowering failed",
    )
    .with_arg(
        "issue",
        "unsupported_mir_lowering_async_value_carrier_not_yet",
    );
    assert_eq!(
        diagnostic.diagnostic_id(),
        Some(DiagnosticId::AsyncValueCarrierNotYet)
    );
    assert_eq!(diagnostic.code, Some("E1829"));
}

#[test]
fn field_map_diagnostics_round_trip_through_registry() {
    for (id, code) in [
        (DiagnosticId::MapHeadCommaRefused, "E1837"),
        (DiagnosticId::MapFieldsLoweringNotYet, "E1838"),
        (DiagnosticId::MapFieldsMultipleSources, "E1842"),
        (DiagnosticId::MapFieldsRequiresSingleBinder, "E1843"),
        (DiagnosticId::MapFieldsCoordinatesUnsupported, "E1844"),
        (DiagnosticId::MapFieldsConversionUnsupported, "E1845"),
        (DiagnosticId::MapClassFieldsUnreachable, "E1865"),
    ] {
        assert_eq!(id.code(), code);
        assert_eq!(lookup_by_code(code).map(|entry| entry.id), Some(id));
        assert_eq!(id.severity(), Severity::Error);
    }
}

#[test]
fn assoc_size_supply_invalid_round_trips_through_registry() {
    let id = DiagnosticId::AssocSizeSupplyInvalid;
    assert_eq!(id.code(), "E1839");
    assert_eq!(lookup_by_code("E1839").map(|entry| entry.id), Some(id));
    assert_eq!(id.severity(), Severity::Error);
}

#[test]
fn tensor_window_registry_and_envelope_refinement() {
    assert!(is_retired_code("E1289"));
    assert!(lookup_by_code("E1289").is_none());
    for (id, code) in [
        (DiagnosticId::TensorSliceViewRequiresStaticShape, "E1846"),
        (DiagnosticId::TensorSliceViewTargetUnsupported, "E1847"),
        (
            DiagnosticId::UnsupportedMirLoweringTensorSliceWindowUsedAsAValueNotYet,
            "E1848",
        ),
        (
            DiagnosticId::UnsupportedMirLoweringTensorSliceWindowAsACopyIntoTargetNotYet,
            "E1849",
        ),
    ] {
        assert_eq!(lookup_by_code(code).map(|entry| entry.id), Some(id));
        assert_eq!(id.code(), code);
    }
    for (issue, id) in [
        (
            "unsupported_mir_lowering_tensor_slice_window_used_as_a_value_not_yet",
            DiagnosticId::UnsupportedMirLoweringTensorSliceWindowUsedAsAValueNotYet,
        ),
        (
            "unsupported_mir_lowering_tensor_slice_window_as_a_copy_into_target_not_yet",
            DiagnosticId::UnsupportedMirLoweringTensorSliceWindowAsACopyIntoTargetNotYet,
        ),
    ] {
        for envelope in [
            DiagnosticId::PackageBuildFailed,
            DiagnosticId::CodegenSourceReemissionFailed,
        ] {
            let diagnostic =
                Diagnostic::from_id_bridged_with_message(envelope, "MIR lowering failed")
                    .with_arg("issue", issue);
            assert_eq!(diagnostic.diagnostic_id(), Some(id));
        }
    }
}

#[test]
fn space_traversal_host_index_registry_and_envelope_refinement() {
    for (issue, id, code) in [
        (
            "unsupported_mir_lowering_space_traversal_capacity_exceeds_host_index_range_not_yet",
            DiagnosticId::SpaceTraversalCapacityExceedsHostIndex,
            "E2039",
        ),
        (
            "unsupported_mir_lowering_space_axis_range_exceeds_host_index_arithmetic_not_yet",
            DiagnosticId::SpaceAxisRangeExceedsHostIndex,
            "E2040",
        ),
    ] {
        assert_eq!(id.code(), code);
        assert_eq!(lookup_by_code(code).map(|entry| entry.id), Some(id));
        assert_ne!(id, DiagnosticId::CodegenUnsupportedNotYet);
        assert_ne!(id, DiagnosticId::SpaceCapacityOverflow);
        assert_ne!(id, DiagnosticId::RationalOperatorRefused);
        for envelope in [
            DiagnosticId::PackageBuildFailed,
            DiagnosticId::CodegenSourceReemissionFailed,
        ] {
            let diagnostic =
                Diagnostic::from_id_bridged_with_message(envelope, "MIR lowering failed")
                    .with_arg("issue", issue);
            assert_eq!(diagnostic.diagnostic_id(), Some(id));
            assert_eq!(diagnostic.code, Some(code));
        }
    }
}

#[test]
fn associated_size_bound_diagnostics_round_trip() {
    for (id, code) in [
        (DiagnosticId::AssocSizeParamUnbounded, "E1931"),
        (DiagnosticId::AssocSizeMemberUnknown, "E1932"),
    ] {
        assert_eq!(id.code(), code);
        assert_eq!(lookup_by_code(code).map(|entry| entry.id), Some(id));
        assert_eq!(id.severity(), Severity::Error);
    }
}
