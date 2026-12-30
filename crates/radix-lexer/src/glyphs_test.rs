use super::*;

#[test]
fn simulated_edition_transition_emits_canonical_with_advisory_before_retired_and_tombstone_at_retired()
 {
    let simulated = DeprecatedGlyphSpec {
        glyph: '·',
        canonical: CanonicalGlyphToken::MiddleDot,
        replacement: "⋅",
        id: DiagnosticId::DotGlyphRetired,
        retired: Some(Edition::Hyginus),
        purged: None,
    };
    let span = Span::new(2, 4);

    // In Balbus (`edition < Hyginus`): canonical token + MachineApplicable advisory.
    let pre = classify_deprecated_glyph(&simulated, Edition::Balbus, span);
    match pre {
        GlyphLexAction::Canonical { kind, advisory } => {
            assert_eq!(kind, TokenKind::MiddleDot);
            assert_eq!(
                advisory,
                LexAdvisory::DeprecatedGlyph {
                    id: DiagnosticId::DotGlyphRetired,
                    glyph: '·',
                    replacement: "⋅",
                    span,
                }
            );
            let fix = advisory.fix();
            assert_eq!(fix.applicability, FixApplicability::MachineApplicable);
            assert_eq!(fix.edits.len(), 1);
            assert_eq!(fix.edits[0].span, span);
            assert_eq!(fix.edits[0].replacement, "⋅");
        }
        other => panic!("expected Canonical before retirement, got {other:?}"),
    }

    // In Hyginus (`edition >= Hyginus`): generic RetiredGlyph recovery token.
    let post = classify_deprecated_glyph(&simulated, Edition::Hyginus, span);
    assert_eq!(
        post,
        GlyphLexAction::Retired {
            kind: TokenKind::RetiredGlyph {
                canonical: CanonicalGlyphToken::MiddleDot,
                id: DiagnosticId::DotGlyphRetired,
            }
        }
    );
}

#[test]
fn every_deprecated_glyph_roundtrips_through_lookup_by_canonical_and_id() {
    for spec in DEPRECATED_GLYPHS {
        assert_eq!(lookup_deprecated_glyph(spec.glyph), Some(spec));
        assert_eq!(
            lookup_retired_glyph_spec(spec.canonical, spec.id),
            Some(spec)
        );
    }
}

#[test]
fn purged_glyph_stops_emitting_tombstone_and_live_table_respects_purge_horizon() {
    let purged_at_hyginus = DeprecatedGlyphSpec {
        glyph: '·',
        canonical: CanonicalGlyphToken::MiddleDot,
        replacement: "⋅",
        id: DiagnosticId::DotGlyphRetired,
        retired: Some(Edition::Balbus),
        purged: Some(Edition::Hyginus),
    };
    let span = Span::new(0, 2);
    assert!(matches!(
        classify_deprecated_glyph(&purged_at_hyginus, Edition::Balbus, span),
        GlyphLexAction::Retired { .. }
    ));
    assert_eq!(
        classify_deprecated_glyph(&purged_at_hyginus, Edition::Hyginus, span),
        GlyphLexAction::Purged
    );

    for spec in DEPRECATED_GLYPHS {
        assert!(
            spec.purged.is_none_or(|purged| Edition::LATEST < purged),
            "DEPRECATED_GLYPHS entry '{}' ({:?}) reached its purge edition {:?} <= {:?} and must be deleted",
            spec.glyph,
            spec.id,
            spec.purged,
            Edition::LATEST,
        );
    }
}

#[test]
fn operator_glyphs_are_unique_active_non_ascii_tokens() {
    let mut seen = std::collections::BTreeSet::new();
    for &ch in OPERATOR_GLYPHS {
        assert!(!ch.is_ascii(), "expected non-ASCII glyph, got {ch:?}");
        assert!(seen.insert(ch), "duplicate OPERATOR_GLYPHS entry {ch:?}");
        assert!(
            lookup_deprecated_glyph(ch).is_none(),
            "deprecated glyph {ch:?} must not appear in OPERATOR_GLYPHS"
        );
        let lexed = crate::lex(&ch.to_string());
        assert!(
            lexed.errors.is_empty(),
            "OPERATOR_GLYPHS entry {ch:?} produced lex errors: {:?}",
            lexed.errors
        );
        let first = &lexed.tokens[0].kind;
        assert!(
            !matches!(
                first,
                TokenKind::Error | TokenKind::Ident(_) | TokenKind::Eof
            ),
            "OPERATOR_GLYPHS entry {ch:?} lexed as unexpected token {first:?}"
        );
    }
}
