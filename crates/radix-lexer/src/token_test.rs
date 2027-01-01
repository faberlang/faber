//! Span merge and `TokenKind` classification contract (keyword, comment,
//! trivia).

use super::{Span, Symbol, TokenKind};

#[test]
fn span_merge_covers_both_inputs() {
    assert_eq!(Span::new(10, 12).merge(Span::new(2, 4)), Span::new(2, 12));
}

#[test]
fn unregistered_statement_spellings_are_plain_identifiers() {
    use crate::{lex, lookup_keyword_spec};

    // tempta / demum / emitte have no keyword spec behind them; each must lex
    // as an ordinary identifier.
    for spelling in ["tempta", "demum", "emitte"] {
        assert!(
            lookup_keyword_spec(spelling).is_none(),
            "{spelling} must not be a registered keyword"
        );
        let result = lex(spelling);
        assert!(result.errors.is_empty(), "{spelling} must lex cleanly");
        assert!(
            matches!(result.tokens[0].kind, TokenKind::Ident(_)),
            "{spelling} must lex as an identifier, got {:?}",
            result.tokens[0].kind
        );
    }

    let ident = lex("emitte_suffix");
    assert!(matches!(ident.tokens[0].kind, TokenKind::Ident(_)));
}

#[test]
fn pro_is_a_tokenless_contextual_row_that_lexes_as_an_identifier() {
    use crate::{KeywordOwner, KeywordScope, lex, lookup_keyword_spec};

    let spec = lookup_keyword_spec("pro").expect("pro has a registry row (K3 grouping word)");
    assert!(spec.token_kind.is_none(), "pro must stay tokenless");
    assert!(matches!(
        spec.scope,
        KeywordScope::Contextual(owners)
            if owners.contains(&KeywordOwner::ReductionGroup)
                && owners.contains(&KeywordOwner::ScanGroup)
    ));

    let result = lex("pro");
    assert!(result.errors.is_empty(), "pro must lex cleanly");
    assert!(
        matches!(result.tokens[0].kind, TokenKind::Ident(_)),
        "pro must lex as an identifier, got {:?}",
        result.tokens[0].kind
    );
}

#[test]
fn identifiers_and_comments_have_no_keyword_registry_spelling() {
    use crate::keyword_spelling_for_token;

    assert_eq!(
        keyword_spelling_for_token(&TokenKind::Ident(Symbol(0))),
        None
    );
    assert_eq!(
        keyword_spelling_for_token(&TokenKind::Underscore(Symbol(1))),
        None
    );
    assert_eq!(
        keyword_spelling_for_token(&TokenKind::LineComment(Symbol(2))),
        None
    );
    assert!(TokenKind::LineComment(Symbol(2)).is_comment());
    assert!(TokenKind::LineComment(Symbol(2)).is_trivia());
    assert!(TokenKind::InlineLineComment(Symbol(3)).is_comment());
    assert!(TokenKind::InlineLineComment(Symbol(3)).is_trivia());
    assert!(TokenKind::Newline.is_trivia());
    assert!(!TokenKind::Newline.is_comment());
}

#[test]
fn conversion_assign_glyph_pins_exact_scalar_mapping() {
    // Visual similarity is never permission to normalize a neighbor glyph.
    assert_eq!('\u{21A4}', '↤');
    assert_ne!('\u{21A4}', '\u{2190}'); // ← ordinary assignment
    assert_ne!('\u{21A4}', '\u{21A6}'); // ↦ explicit conversion
    assert_ne!('\u{21A4}', '\u{21E5}'); // ⇥ inline recovery
    assert_ne!('\u{21A4}', '\u{21C7}'); // ⇇ copy-into
    assert_ne!('\u{21DC}', '\u{21C7}'); // ⇜ sink-into vs ⇇ copy-into
}

#[test]
fn conversion_assign_glyph_lexes_without_error() {
    let result = crate::lex("\u{21A4}");
    assert!(
        result.errors.is_empty(),
        "U+21A4 must lex as a dedicated token; errors: {:?}",
        result.errors
    );
}

#[test]
fn glyph_product_tokens_are_operators_not_registered_keywords() {
    use crate::keyword_spelling_for_token;

    for kind in [
        TokenKind::MiddleDot,
        TokenKind::RetiredGlyph {
            canonical: crate::CanonicalGlyphToken::MiddleDot,
            id: radix_diagnostics::DiagnosticId::DotGlyphRetired,
        },
        TokenKind::Cross,
        TokenKind::CircledTimes,
        TokenKind::CircledDot,
        TokenKind::CircledDivide,
        TokenKind::Maximum,
        TokenKind::Minimum,
        TokenKind::Subset,
        TokenKind::SubsetEq,
        TokenKind::Supset,
        TokenKind::SupsetEq,
        TokenKind::ContainsMember,
        TokenKind::NotContainsMember,
        TokenKind::SquareBelow,
        TokenKind::SquareBelowEq,
        TokenKind::SquareAbove,
        TokenKind::SquareAboveEq,
        TokenKind::Transpose,
        TokenKind::Imaginary,
        TokenKind::SuperscriptInt {
            negative: false,
            value: 2,
        },
        TokenKind::Nabla,
    ] {
        assert_eq!(keyword_spelling_for_token(&kind), None, "{kind:?}");
        assert!(!kind.is_comment(), "{kind:?} must not classify as trivia");
        assert!(!kind.is_trivia(), "{kind:?} must not classify as trivia");
    }
}

#[test]
fn imaginary_glyph_splits_identifiers_before_normalization() {
    for source in ["bⅈ", "b ⅈ", "ⅈb"] {
        let result = crate::lex(source);
        assert!(result.errors.is_empty(), "{source}: {:?}", result.errors);
        let kinds: Vec<_> = result
            .tokens
            .iter()
            .filter(|t| !t.kind.is_trivia())
            .map(|t| &t.kind)
            .collect();
        if source == "ⅈb" {
            assert!(matches!(
                kinds.as_slice(),
                [TokenKind::Imaginary, TokenKind::Ident(_), TokenKind::Eof]
            ));
        } else {
            assert!(matches!(
                kinds.as_slice(),
                [TokenKind::Ident(_), TokenKind::Imaginary, TokenKind::Eof]
            ));
        }
    }
    let ordinary = crate::lex("bi");
    assert!(ordinary.errors.is_empty());
    assert!(matches!(ordinary.tokens[0].kind, TokenKind::Ident(_)));
    assert!(
        !ordinary
            .tokens
            .iter()
            .any(|t| t.kind == TokenKind::Imaginary)
    );
}

#[test]
fn transpose_lexes_as_dedicated_postfix_operator() {
    let result = crate::lex("x⊺");
    assert!(
        result.errors.is_empty(),
        "U+22BA must lex cleanly: {:?}",
        result.errors
    );
    assert!(
        result
            .tokens
            .iter()
            .any(|token| token.kind == TokenKind::Transpose)
    );
    let retired = crate::lex("xᵀ");
    assert!(retired.errors.is_empty());
    assert!(retired.tokens.iter().any(|token| {
        token.kind
            == TokenKind::RetiredGlyph {
                canonical: crate::CanonicalGlyphToken::Transpose,
                id: radix_diagnostics::DiagnosticId::TransposeGlyphRetired,
            }
    }));
}

#[test]
fn nabla_lexes_as_dedicated_gradient_operator() {
    let result = crate::lex("loss(x) ∇");
    assert!(
        result.errors.is_empty(),
        "U+2207 must lex cleanly; errors: {:?}",
        result.errors
    );
    assert!(
        result
            .tokens
            .iter()
            .any(|token| token.kind == TokenKind::Nabla),
        "∇ must produce TokenKind::Nabla, got {:?}",
        result.tokens
    );
}

// EOT-3L: U+21C7 is one exact operator token, never a keyword identity, and
// stays distinct from the live arrow family.
#[test]
fn eot_transfer_glyph_is_a_dedicated_non_keyword_token() {
    let result = crate::lex("\u{21C7}");
    assert!(result.errors.is_empty(), "{:?}", result.errors);
    assert!(
        result
            .tokens
            .iter()
            .any(|token| token.kind == TokenKind::Transfer),
        "U+21C7 must lex as the dedicated Transfer token, got {:?}",
        result.tokens
    );
    assert!(
        !result
            .tokens
            .iter()
            .any(|token| token.kind == TokenKind::Error),
        "U+21C7 must not produce the Error recovery token"
    );
    // Distinct from every live arrow-family token.
    assert_ne!(TokenKind::Transfer, TokenKind::Assign); // ←
    assert_ne!(TokenKind::Transfer, TokenKind::Conversio); // ↦
    assert_ne!(TokenKind::Transfer, TokenKind::ExitArrow); // ⇥
    assert_ne!(TokenKind::Transfer, TokenKind::Arrow); // →
    assert_ne!(TokenKind::Transfer, TokenKind::BitwiseShl); // ⇐
    assert_ne!(TokenKind::Transfer, TokenKind::BitwiseShr); // ⇒
}

#[test]
fn radical_glyphs_pin_exact_scalars() {
    // Visual similarity is never permission to normalize a neighbor glyph.
    assert_eq!('\u{221A}', '√');
    assert_eq!('\u{221B}', '∛');
    assert_eq!('\u{221C}', '∜');
}

#[test]
fn radical_glyphs_are_distinct_kinds() {
    // Each prefix radical is its own token kind, never a spelling of another.
    assert_ne!(TokenKind::RadicalSqrt, TokenKind::RadicalCbrt); // √ vs ∛
    assert_ne!(TokenKind::RadicalSqrt, TokenKind::RadicalFourth); // √ vs ∜
    assert_ne!(TokenKind::RadicalCbrt, TokenKind::RadicalFourth); // ∛ vs ∜
    // Visual similarity to negation never merges a radical with ∼ or -.
    assert_ne!(TokenKind::RadicalSqrt, TokenKind::BitwiseNot); // √ vs ∼
    assert_ne!(TokenKind::RadicalSqrt, TokenKind::Minus); // √ vs -
    assert_ne!(TokenKind::RadicalCbrt, TokenKind::BitwiseNot); // ∛ vs ∼
    assert_ne!(TokenKind::RadicalCbrt, TokenKind::Minus); // ∛ vs -
    assert_ne!(TokenKind::RadicalFourth, TokenKind::BitwiseNot); // ∜ vs ∼
    assert_ne!(TokenKind::RadicalFourth, TokenKind::Minus); // ∜ vs -
}

#[test]
fn radical_glyph_tokens_are_operators_not_registered_keywords() {
    use crate::keyword_spelling_for_token;

    // Locale-invariant glyphs: there is no word twin behind any radical kind.
    for kind in [
        TokenKind::RadicalSqrt,
        TokenKind::RadicalCbrt,
        TokenKind::RadicalFourth,
    ] {
        assert_eq!(keyword_spelling_for_token(&kind), None, "{kind:?}");
        assert!(
            !kind.is_comment(),
            "{kind:?} must not classify as a comment"
        );
        assert!(!kind.is_trivia(), "{kind:?} must not classify as trivia");
    }

    let result = crate::lex("\u{221B}");
    assert!(
        result.errors.is_empty(),
        "U+221B must lex as a dedicated token; errors: {:?}",
        result.errors
    );
    assert!(
        result.tokens[0].kind == TokenKind::RadicalCbrt,
        "U+221B must lex as RadicalCbrt, got {:?}",
        result.tokens[0].kind
    );
}

#[test]
fn math_atoms_lex_as_their_own_tokens() {
    use crate::MathAtom;
    for (source, atom) in [("π", MathAtom::Pi)] {
        let result = crate::lex(source);
        assert!(result.errors.is_empty(), "{source}: {:?}", result.errors);
        assert_eq!(result.tokens[0].kind, TokenKind::MathAtom(atom));
    }
}

#[test]
fn script_e_normalizes_like_e() {
    let result = crate::lex("ℯ ⅇ 𝑒 e ℯx ⅇx 𝑒x ex xℯ xⅇ x𝑒 xe ℯπ ⅇπ 𝑒π eπ");
    assert!(result.errors.is_empty(), "{:?}", result.errors);
    for (group, expected) in result.tokens[..16]
        .chunks_exact(4)
        .zip(["e", "ex", "xe", "eπ"])
    {
        let TokenKind::Ident(symbol) = group[0].kind else {
            panic!("expected identifier, got {:?}", group[0].kind);
        };
        assert_eq!(result.interner.resolve(symbol), expected);
        for token in group {
            assert_eq!(token.kind, group[0].kind);
        }
    }
    assert_eq!(result.tokens.len(), 17); // Four groups plus EOF.
}

#[test]
fn script_e_adjacent_to_pi_preserves_atom_boundary() {
    let result = crate::lex("ℯ π ⅇ π 𝑒 π e");
    assert!(result.errors.is_empty(), "{:?}", result.errors);
    for (index, token) in result.tokens[..7].iter().enumerate() {
        if index % 2 == 0 {
            let TokenKind::Ident(symbol) = token.kind else {
                panic!("expected identifier, got {:?}", token.kind);
            };
            assert_eq!(result.interner.resolve(symbol), "e");
        } else {
            assert_eq!(token.kind, TokenKind::MathAtom(crate::MathAtom::Pi));
        }
    }
    assert_eq!(result.tokens.len(), 8);
}

#[test]
fn an_atom_glyph_inside_a_name_stays_part_of_the_name() {
    let result = crate::lex("xπ");
    assert!(result.errors.is_empty(), "{:?}", result.errors);
    assert!(matches!(result.tokens[0].kind, TokenKind::Ident(_)));
    assert!(
        !result
            .tokens
            .iter()
            .any(|token| matches!(token.kind, TokenKind::MathAtom(_)))
    );
}

#[test]
fn math_atom_digits_round_to_the_f64_constant() {
    use crate::MathAtom;
    for atom in [MathAtom::Pi] {
        let parsed: f64 = atom.digits().parse().expect("digits parse");
        assert_eq!(parsed.to_bits(), atom.value().to_bits(), "{atom:?}");
    }
}

#[test]
fn set_minus_glyph_lexes_as_dedicated_operator() {
    let result = crate::lex("A ∖ B");
    assert!(
        result.errors.is_empty(),
        "U+2216 must lex cleanly: {:?}",
        result.errors
    );
    let kinds: Vec<_> = result
        .tokens
        .iter()
        .filter(|t| !t.kind.is_trivia())
        .map(|t| &t.kind)
        .collect();
    assert!(matches!(
        kinds.as_slice(),
        [
            TokenKind::Ident(_),
            TokenKind::SetMinus,
            TokenKind::Ident(_),
            TokenKind::Eof
        ]
    ));
    assert_eq!(
        crate::keyword_spelling_for_token(&TokenKind::SetMinus),
        None
    );
    assert!(!TokenKind::SetMinus.is_comment());
    assert!(!TokenKind::SetMinus.is_trivia());

    // ASCII backslash must never become SetMinus.
    let ascii = crate::lex("A \\ B");
    assert!(!ascii.errors.is_empty());
    assert!(!ascii.tokens.iter().any(|t| t.kind == TokenKind::SetMinus));
}
