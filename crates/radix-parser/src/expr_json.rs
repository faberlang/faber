//! JSON literal island parser (`{ "key": value, ... }`).

use super::*;
use radix_syntax::{ExprKind, JsonMember, JsonValue, Literal};

impl Parser {
    /// Parse a JSON object literal whose opening `{` has already been consumed.
    ///
    /// Caller has advanced past `{`; this method consumes the closing `}`.
    /// Returns a literal `ExprKind`, not an outer `Expr` or a runtime object
    /// construction. The caller supplies the outer ID/span. Nested values cannot
    /// reference bindings; malformed members and missing braces are errors.
    pub(super) fn parse_json_literal(&mut self) -> Result<ExprKind, ParseError> {
        let members = self.parse_json_object_members()?;
        Ok(ExprKind::Literal(Literal::JsonValue(JsonValue::Object(
            members,
        ))))
    }

    /// Parse `"key": value` members and consume `}` after the opening `{`.
    ///
    /// Empty objects return an empty vector. Members retain source order and key
    /// spans; duplicate keys are not rejected here. The shared separator helper
    /// rejects missing/trailing commas, and EOF still requires a closing brace.
    fn parse_json_object_members(&mut self) -> Result<Vec<JsonMember>, ParseError> {
        let mut members = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
            let key_span = self.current_span();
            let key = self.parse_json_key()?;
            self.expect_issue(&TokenKind::Colon, DiagnosticId::JsonKeySeparator)?;
            let value = self.parse_json_value()?;
            members.push(JsonMember {
                key_span,
                key,
                value,
            });
            if !self.consume_item_separator(&TokenKind::RBrace, "json_object_members")? {
                break;
            }
        }
        self.expect_issue(&TokenKind::RBrace, DiagnosticId::JsonObjectEnd)?;
        Ok(members)
    }

    /// JSON keys must be quoted strings. Bare identifiers are rejected to keep
    /// JSON grammar unambiguous with Faber shorthand.
    fn parse_json_key(&mut self) -> Result<Symbol, ParseError> {
        if let Some(error) = self.nested_await_refusal() {
            return Err(error);
        }
        match self.peek().kind {
            TokenKind::String(sym) => {
                self.advance();
                Ok(sym)
            }
            TokenKind::Ident(_) => Err(self.expected_expression_error(DiagnosticId::JsonQuotedKey)),
            _ => Err(self.expected_expression_error(DiagnosticId::JsonStringKey)),
        }
    }

    /// Parse one JSON value: object, array, string, number, `true`, `false`,
    /// `null`. These three wire spellings are matched literally as identifiers,
    /// independently of the Faber reader's boolean and null keyword spellings.
    ///
    /// Nested object members and array elements re-enter here, so the shared
    /// grammar-depth budget covers the island even though no nested Faber
    /// expression is parsed. Non-constant values return a structured error.
    fn parse_json_value(&mut self) -> Result<JsonValue, ParseError> {
        let start = self.current_span();
        self.nested(ParseErrorKind::ExpressionInvalid, start, |parser| {
            parser.parse_json_value_body()
        })
    }

    /// JSON value body beneath the depth guard in `parse_json_value`.
    ///
    /// Integer magnitudes must fit `i64`; arbitrary-size integers are rejected.
    /// Both floating token shapes become `Fractus`, without retaining authored
    /// numeric text. Registry keyword spellings and other names have distinct
    /// diagnostics.
    fn parse_json_value_body(&mut self) -> Result<JsonValue, ParseError> {
        if let Some(error) = self.nested_await_refusal() {
            return Err(error);
        }
        match &self.peek().kind {
            TokenKind::LBrace => {
                self.advance();
                Ok(JsonValue::Object(self.parse_json_object_members()?))
            }
            TokenKind::LBracket => self.parse_json_array_value(),
            TokenKind::String(sym) => {
                let sym = *sym;
                self.advance();
                Ok(JsonValue::String(sym))
            }
            TokenKind::Integer(n) => {
                let n = *n;
                self.advance();
                // JSON numbers keep a signed i64 wire contract; the u64
                // magnitude crosses only through this checked boundary.
                let n = i64::try_from(n)
                    .map_err(|_| self.json_unexpected_error(DiagnosticId::JsonIntegerOverflow))?;
                Ok(JsonValue::Int(n))
            }
            TokenKind::BigInteger(_) => {
                Err(self.json_unexpected_error(DiagnosticId::JsonIntegerOverflow))
            }
            TokenKind::FloatText { value, .. } => {
                let n = *value;
                self.advance();
                Ok(JsonValue::Float(n))
            }
            TokenKind::Minus => self.parse_json_negative_number(),
            TokenKind::Ident(sym) => {
                let sym = *sym;
                let text = self.interner.resolve(sym).to_owned();
                self.advance_non_keyword();
                match text.as_str() {
                    "true" => Ok(JsonValue::Bool(true)),
                    "false" => Ok(JsonValue::Bool(false)),
                    "null" => Ok(JsonValue::Null),
                    _ if lookup_keyword_spec(&text).is_some() => {
                        // A Faber keyword leaked into a JSON island — tokenless
                        // keywords like `verum` arrive as identifiers. JSON
                        // values use wire tokens `true`/`false`/`null`.
                        Err(self.json_unexpected_error(DiagnosticId::JsonFaberKeywordValue))
                    }
                    _ => Err(self.json_unexpected_error(DiagnosticId::JsonUnknownIdentifierValue)),
                }
            }
            _ => Err(self.json_unexpected_error(DiagnosticId::ExpectedJsonValue)),
        }
    }

    /// Consume a nested JSON array starting on `[`, including its closing `]`.
    ///
    /// Empty arrays return an empty vector; nested values preserve source order.
    /// This is called only within the JSON island. A root expression beginning
    /// with `[` uses the Faber array parser, not this constant-value production.
    fn parse_json_array_value(&mut self) -> Result<JsonValue, ParseError> {
        self.advance();
        let mut elements = Vec::new();
        while !self.check(&TokenKind::RBracket) && !self.is_at_end() {
            elements.push(self.parse_json_value()?);
            if !self.consume_item_separator(&TokenKind::RBracket, "json_array_elements")? {
                break;
            }
        }
        self.expect_issue(&TokenKind::RBracket, DiagnosticId::JsonArrayEnd)?;
        Ok(JsonValue::Array(elements))
    }

    /// Parse a negative JSON number with the cursor on `Minus`.
    ///
    /// The next token must be integer or floating-point syntax; trivia between
    /// sign and magnitude is skipped as usual. Integer magnitude is converted
    /// to `i64` before negation, so the current implementation rejects `2^63`
    /// even though its negation is `i64::MIN`. Larger integer tokens are refused
    /// rather than wrapped; floating values are negated without a range check.
    fn parse_json_negative_number(&mut self) -> Result<JsonValue, ParseError> {
        self.advance();
        if let Some(error) = self.nested_await_refusal() {
            return Err(error);
        }
        match &self.peek().kind {
            TokenKind::Integer(n) => {
                let n = *n;
                self.advance();
                // The magnitude must fit the signed JSON wire domain. The
                // i64::MIN magnitude (2^63) is rejected rather than wrapped.
                let n = i64::try_from(n)
                    .map_err(|_| self.json_unexpected_error(DiagnosticId::JsonIntegerUnderflow))?;
                Ok(JsonValue::Int(-n))
            }
            TokenKind::BigInteger(_) => {
                Err(self.json_unexpected_error(DiagnosticId::JsonIntegerUnderflow))
            }
            TokenKind::FloatText { value, .. } => {
                let n = -*value;
                self.advance();
                Ok(JsonValue::Float(n))
            }
            _ => Err(self.json_unexpected_error(DiagnosticId::ExpectedJsonNumberAfterMinus)),
        }
    }

    /// Build an `Unexpected` diagnostic at the current token with a stable JSON issue key.
    fn json_unexpected_error(&self, id: DiagnosticId) -> ParseError {
        ParseError::from_id(id, ParseErrorKind::Unexpected, self.current_span())
    }
}
