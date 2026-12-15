//! Contextual policy-generic parameter recognition.

use super::{Parser, TokenKind};

impl Parser {
    /// Whether the current word opens a contextual `via V` policy generic parameter.
    ///
    /// A lone `<via>` or `<via = T>` / `<via implet C>` keeps `via` as an ordinary type
    /// parameter name; any other token after `via` enters policy-parameter parsing so
    /// `<via V>` succeeds and malformed `<via 123>` diagnoses cleanly.
    pub(super) fn starts_via_generic_param(&self) -> bool {
        self.check_keyword_ident(TokenKind::Via)
            && !matches!(
                self.peek_at(1).kind,
                TokenKind::Comma | TokenKind::GtAscii | TokenKind::Eq
            )
            && !matches!(
                self.keyword_ident_at(1),
                Some(TokenKind::Implet | TokenKind::Vel)
            )
    }
}
