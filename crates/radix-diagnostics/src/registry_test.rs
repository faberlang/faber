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

    // Legacy codes retain `CODE:issue` lookup keys unchanged.
    let legacy = Diagnostic::error("legacy")
        .with_code("SEM010")
        .with_arg("issue", "type_mismatch");
    assert_eq!(legacy.lookup_key().as_deref(), Some("SEM010:type_mismatch"));
}
