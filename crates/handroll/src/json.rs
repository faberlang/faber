//! JSON (RFC 8259) parsed into a value model that compares by meaning.
//!
//! Two documents are equal when their values are: object key order and whitespace do not matter,
//! array order does, and numbers compare by exact decimal value (`1`, `1.0` and `10e-1` are equal;
//! nothing is rounded through a float). Strings compare after escape decoding. A duplicate object
//! key is a parse error rather than a silent overwrite, so a comparison never depends on which copy
//! a parser kept. This module is for comparing documents, not for building them.

use std::collections::BTreeMap;

/// A parsed JSON value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JsonValue {
    /// `null`.
    Null,
    /// `true` or `false`.
    Bool(bool),
    /// An exact decimal number in canonical form.
    Number(Decimal),
    /// A string after escape decoding.
    String(String),
    /// Elements in order.
    Array(Vec<JsonValue>),
    /// Keys in sorted order; equality ignores the order they were written in.
    Object(BTreeMap<String, JsonValue>),
}

/// An exact decimal `±digits × 10^exponent`, canonical so that equal values have equal fields.
///
/// `digits` has no leading or trailing zeros; zero is the empty digit string with exponent zero
/// and is never negative.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decimal {
    negative: bool,
    digits: String,
    exponent: i64,
}

/// Why a document is not valid JSON, with the byte offset where parsing stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonError {
    /// Byte offset into the input.
    pub offset: usize,
    /// What was expected or found there.
    pub reason: &'static str,
}

impl std::fmt::Display for JsonError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} at byte {}", self.reason, self.offset)
    }
}

impl std::error::Error for JsonError {}

/// Parse one complete JSON document; surrounding whitespace is allowed.
///
/// # Errors
///
/// Returns [`JsonError`] for any syntax error, trailing content, a duplicate object key, an
/// invalid escape, or a number whose exponent does not fit in `i64`.
pub fn parse(text: &str) -> Result<JsonValue, JsonError> {
    let mut parser = Parser {
        bytes: text.as_bytes(),
        text,
        at: 0,
        depth: 0,
    };
    let value = parser.value()?;
    parser.whitespace();
    if parser.at != parser.bytes.len() {
        return Err(parser.error("trailing content after the document"));
    }
    Ok(value)
}

/// Parse JSON Lines: one document per non-blank line. The error carries the one-based line.
///
/// # Errors
///
/// Returns the first line that does not parse, with its [`JsonError`].
pub fn parse_lines(text: &str) -> Result<Vec<JsonValue>, (usize, JsonError)> {
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(index, line)| parse(line).map_err(|error| (index + 1, error)))
        .collect()
}

/// Nesting deeper than this is refused rather than recursing without bound.
const MAX_DEPTH: usize = 512;

struct Parser<'a> {
    bytes: &'a [u8],
    text: &'a str,
    at: usize,
    depth: usize,
}

impl Parser<'_> {
    const fn error(&self, reason: &'static str) -> JsonError {
        JsonError {
            offset: self.at,
            reason,
        }
    }

    fn whitespace(&mut self) {
        while matches!(self.bytes.get(self.at), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
    }

    fn eat(&mut self, byte: u8) -> bool {
        let found = self.bytes.get(self.at) == Some(&byte);
        if found {
            self.at += 1;
        }
        found
    }

    fn keyword(&mut self, word: &str, value: JsonValue) -> Result<JsonValue, JsonError> {
        if self.text[self.at..].starts_with(word) {
            self.at += word.len();
            Ok(value)
        } else {
            Err(self.error("expected a value"))
        }
    }

    fn value(&mut self) -> Result<JsonValue, JsonError> {
        self.whitespace();
        match self.bytes.get(self.at) {
            Some(b'n') => self.keyword("null", JsonValue::Null),
            Some(b't') => self.keyword("true", JsonValue::Bool(true)),
            Some(b'f') => self.keyword("false", JsonValue::Bool(false)),
            Some(b'"') => self.string().map(JsonValue::String),
            Some(b'[') => self.nested(Self::array),
            Some(b'{') => self.nested(Self::object),
            Some(b'-' | b'0'..=b'9') => self.number().map(JsonValue::Number),
            _ => Err(self.error("expected a value")),
        }
    }

    fn nested(
        &mut self,
        parse: fn(&mut Self) -> Result<JsonValue, JsonError>,
    ) -> Result<JsonValue, JsonError> {
        if self.depth == MAX_DEPTH {
            return Err(self.error("nesting is too deep"));
        }
        self.depth += 1;
        let value = parse(self);
        self.depth -= 1;
        value
    }

    fn array(&mut self) -> Result<JsonValue, JsonError> {
        self.at += 1;
        let mut items = Vec::new();
        self.whitespace();
        if self.eat(b']') {
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.value()?);
            self.whitespace();
            if self.eat(b']') {
                return Ok(JsonValue::Array(items));
            }
            if !self.eat(b',') {
                return Err(self.error("expected `,` or `]`"));
            }
        }
    }

    fn object(&mut self) -> Result<JsonValue, JsonError> {
        self.at += 1;
        let mut members = BTreeMap::new();
        self.whitespace();
        if self.eat(b'}') {
            return Ok(JsonValue::Object(members));
        }
        loop {
            self.whitespace();
            if self.bytes.get(self.at) != Some(&b'"') {
                return Err(self.error("expected a string key"));
            }
            let key_at = self.at;
            let key = self.string()?;
            self.whitespace();
            if !self.eat(b':') {
                return Err(self.error("expected `:`"));
            }
            let value = self.value()?;
            if members.insert(key, value).is_some() {
                return Err(JsonError {
                    offset: key_at,
                    reason: "duplicate object key",
                });
            }
            self.whitespace();
            if self.eat(b'}') {
                return Ok(JsonValue::Object(members));
            }
            if !self.eat(b',') {
                return Err(self.error("expected `,` or `}`"));
            }
        }
    }

    fn string(&mut self) -> Result<String, JsonError> {
        self.at += 1;
        let mut out = String::new();
        loop {
            let start = self.at;
            while let Some(&byte) = self.bytes.get(self.at) {
                if byte == b'"' || byte == b'\\' || byte < 0x20 {
                    break;
                }
                self.at += 1;
            }
            out.push_str(&self.text[start..self.at]);
            match self.bytes.get(self.at) {
                Some(b'"') => {
                    self.at += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.at += 1;
                    out.push(self.escape()?);
                }
                Some(_) => return Err(self.error("control character in a string")),
                None => return Err(self.error("unterminated string")),
            }
        }
    }

    fn escape(&mut self) -> Result<char, JsonError> {
        let Some(&byte) = self.bytes.get(self.at) else {
            return Err(self.error("unterminated escape"));
        };
        self.at += 1;
        let simple = match byte {
            b'"' => '"',
            b'\\' => '\\',
            b'/' => '/',
            b'b' => '\u{8}',
            b'f' => '\u{c}',
            b'n' => '\n',
            b'r' => '\r',
            b't' => '\t',
            b'u' => return self.unicode_escape(),
            _ => return Err(self.error("invalid escape")),
        };
        Ok(simple)
    }

    fn unicode_escape(&mut self) -> Result<char, JsonError> {
        let high = self.hex4()?;
        if !(0xD800..0xDC00).contains(&high) {
            return char::from_u32(high).ok_or_else(|| self.error("unpaired surrogate"));
        }
        if !(self.eat(b'\\') && self.eat(b'u')) {
            return Err(self.error("unpaired surrogate"));
        }
        let low = self.hex4()?;
        if !(0xDC00..0xE000).contains(&low) {
            return Err(self.error("unpaired surrogate"));
        }
        char::from_u32(0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00))
            .ok_or_else(|| self.error("invalid escape"))
    }

    fn hex4(&mut self) -> Result<u32, JsonError> {
        let digits = self
            .text
            .get(self.at..self.at + 4)
            .ok_or_else(|| self.error("short \\u escape"))?;
        let value =
            u32::from_str_radix(digits, 16).map_err(|_| self.error("invalid \\u escape"))?;
        if !digits.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(self.error("invalid \\u escape"));
        }
        self.at += 4;
        Ok(value)
    }

    fn digits(&mut self) -> &str {
        let start = self.at;
        while self.bytes.get(self.at).is_some_and(u8::is_ascii_digit) {
            self.at += 1;
        }
        &self.text[start..self.at]
    }

    fn number(&mut self) -> Result<Decimal, JsonError> {
        let negative = self.eat(b'-');
        let integer = self.digits().to_owned();
        if integer.is_empty() || (integer.len() > 1 && integer.starts_with('0')) {
            return Err(self.error("invalid number"));
        }
        let fraction = if self.eat(b'.') {
            let fraction = self.digits().to_owned();
            if fraction.is_empty() {
                return Err(self.error("invalid number"));
            }
            fraction
        } else {
            String::new()
        };
        let mut exponent = 0i64;
        if self.eat(b'e') || self.eat(b'E') {
            let sign = if self.eat(b'-') {
                -1
            } else {
                self.eat(b'+');
                1
            };
            let written = self.digits();
            if written.is_empty() {
                return Err(self.error("invalid number"));
            }
            exponent = written
                .parse::<i64>()
                .map_err(|_| self.error("exponent is too large"))?
                .checked_mul(sign)
                .ok_or_else(|| self.error("exponent is too large"))?;
        }
        let fraction_len =
            i64::try_from(fraction.len()).map_err(|_| self.error("number is too long"))?;
        let exponent = exponent
            .checked_sub(fraction_len)
            .ok_or_else(|| self.error("exponent is too large"))?;
        Decimal::canonical(negative, &format!("{integer}{fraction}"), exponent)
            .ok_or_else(|| self.error("exponent is too large"))
    }
}

impl std::fmt::Display for Decimal {
    /// Canonical scientific form, e.g. `-15e-1`; zero is `0`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.digits.is_empty() {
            return f.write_str("0");
        }
        let sign = if self.negative { "-" } else { "" };
        write!(f, "{sign}{}e{}", self.digits, self.exponent)
    }
}

impl Decimal {
    /// Canonicalize `±all_digits × 10^exponent`; `None` when the exponent overflows.
    fn canonical(negative: bool, all_digits: &str, exponent: i64) -> Option<Self> {
        let significant = all_digits.trim_start_matches('0');
        let trimmed = significant.trim_end_matches('0');
        if trimmed.is_empty() {
            return Some(Self {
                negative: false,
                digits: String::new(),
                exponent: 0,
            });
        }
        let dropped = i64::try_from(significant.len() - trimmed.len()).ok()?;
        Some(Self {
            negative,
            digits: trimmed.to_owned(),
            exponent: exponent.checked_add(dropped)?,
        })
    }
}

#[cfg(test)]
#[path = "json_test.rs"]
mod tests;
