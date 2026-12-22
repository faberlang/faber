//! Canonical S-expressions read with bounded depth and printed deterministically.
//!
//! This module is the workspace's small, dependency-free s-expression layer: a value tree
//! ([`Sexp`]), a strict reader ([`parse`]), and two deterministic printers
//! ([`Sexp::to_string_pretty`], [`Sexp::to_string_compact`]). It is not a general Lisp reader:
//! there are no quote macros, dotted pairs, or reader extensibility, and it does not emit
//! diagnostics — callers map [`SexpError`] onto their own. Output is meant to be embedded in
//! `.fab` files and diffed, so two properties are guaranteed by construction:
//!
//! * **No emitted line starts with `+++`**, the `frontmatter.rs` section-marker invariant.
//!   Strings and bar-quoted symbols escape newlines, so they are always one physical line, and
//!   every other emitted line begins with indentation or a safe first character.
//! * **`parse(print(value)) == value`** for every value, where floats compare by bit pattern. NaNs print as `+nan.0x` followed by 16 hexadecimal bits. Integers are exact: an unsigned non-negative literal
//!   that fits `u64` reads as [`Sexp::Uint`], while a `+`-signed literal, a negative literal, or
//!   a positive too wide for `u64` reads as [`Sexp::Int`], and wider literals are refused
//!   instead of rounded, so `+1` and `1` stay distinct the way `-0.0` and `0.0` do. Floats print
//!   in Rust's shortest round-trip
//!   form (`-0.0` keeps its sign) and a finite literal that would overflow to infinity is
//!   refused.
//!
//! The reader accepts whitespace, `;` line comments, double-quoted strings with `\\`, `\"`,
//! `\n`, `\r`, `\t`, and `\xNN` escapes (raw control characters are refused), symbols written
//! bare or bar-quoted `|like this|`, exact integers, floats (whose spelling must contain a `.`
//! or an exponent), the boolean atoms `#true` and `#false`, the short boolean atoms `#t` and
//! `#f`, `#nil`, and the float spellings
//! `+nan.0`, `+nan.0x` followed by 16 hexadecimal bits encoding a NaN, `+inf.0`, and `-inf.0`. A bare atom is any run of non-control, non-delimiter
//! characters that does not shape like one of those reserved forms; anything else — including a
//! symbol that starts with `+++` — must be bar-quoted. Nesting deeper than [`MAX_DEPTH`] is
//! refused instead of overflowing the stack, trailing content after the top-level form is
//! rejected, and malformed input always yields a structured [`SexpError`] with a one-based
//! line, byte column, and byte offset, never a panic.

/// A parsed s-expression.
#[derive(Debug, Clone, PartialEq)]
pub enum Sexp {
    /// Elements in order.
    List(Vec<Sexp>),
    /// An unquoted tag, operator, or sigil (for example `$u/add`, `@h14`, or `-`).
    Symbol(String),
    /// A double-quoted string after escape decoding.
    Str(String),
    /// An exact signed integer. Prints with an explicit sign — `+` for non-negative values
    /// that would also fit [`Sexp::Uint`], `-` for negatives, bare digits only for wider
    /// positives — so the variant survives a print/parse round trip.
    Int(i128),
    /// An exact non-negative integer in `0..=u64::MAX`, printed without a sign.
    Uint(u64),
    /// An IEEE-754 binary64 value, including the exact sign and payload of a NaN.
    Float(f64),
    /// `#true` or `#false`.
    Bool(bool),
    /// `#t` or `#f`: the short boolean atom. It is a value distinct from [`Sexp::Bool`] so a
    /// codec can accept exactly one boolean spelling per field and keep a single wire form.
    ShortBool(bool),
    /// `#nil`.
    Nil,
}

/// Why a document is not a valid s-expression, with where parsing stopped.
///
/// `line` and `column` are one-based; `column` counts bytes since the last newline, so it is a
/// byte offset within the line plus one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SexpError {
    /// Byte offset into the input.
    pub offset: usize,
    /// One-based line of the offending byte.
    pub line: usize,
    /// One-based byte column within [`SexpError::line`].
    pub column: usize,
    /// What was expected or found there.
    pub reason: &'static str,
}

impl std::fmt::Display for SexpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} at line {}, column {} (byte {})",
            self.reason, self.line, self.column, self.offset
        )
    }
}

impl std::error::Error for SexpError {}

/// Nesting deeper than this is refused rather than recursing without bound.
pub const MAX_DEPTH: usize = 1024;

/// Parse one complete s-expression document; surrounding whitespace and `;` comments are allowed.
///
/// # Errors
///
/// Returns [`SexpError`] for any syntax error, a literal whose integer or float value is not
/// exact, nesting deeper than [`MAX_DEPTH`], or trailing content after the top-level form. It
/// never panics on malformed input.
pub fn parse(text: &str) -> Result<Sexp, SexpError> {
    let mut parser = Parser {
        bytes: text.as_bytes(),
        text,
        at: 0,
        depth: 0,
    };
    let value = parser.value()?;
    parser.skip_ignorable();
    if parser.at != parser.bytes.len() {
        return Err(parser.error("trailing content after the top-level form"));
    }
    Ok(value)
}

/// How an atom shapes like a number; shared by the reader and the printer's bare-symbol decision
/// so both agree on which spellings are numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Numeric {
    Integer,
    Float,
}

/// Delimits atoms; every other character inside a bare atom belongs to it.
fn is_delimiter(byte: u8) -> bool {
    matches!(
        byte,
        b'(' | b')' | b'"' | b';' | b'|' | b' ' | b'\t' | b'\n' | b'\r'
    )
}

fn all_digits(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit())
}

fn signed_digits(text: &str) -> bool {
    all_digits(text.strip_prefix(['+', '-']).unwrap_or(text))
}

/// The numeric atom shape `text` has, if any. Integers are sign and digits only; floats have a
/// `.` or an exponent, so `1`, `1.0`, `1e9`, and `+1.5e-3` shape as numbers while `1e`, `.5`,
/// and `1.2.3` do not.
fn numeric_shape(text: &str) -> Option<Numeric> {
    let body = text.strip_prefix(['+', '-']).unwrap_or(text);
    let (mantissa, exponent) = match body.split_once(['e', 'E']) {
        Some((mantissa, exponent)) => {
            if !signed_digits(exponent) {
                return None;
            }
            (mantissa, true)
        }
        None => (body, false),
    };
    let mut has_dot = false;
    let digits_ok = match mantissa.split_once('.') {
        Some((whole, fraction)) => {
            has_dot = true;
            all_digits(whole) && (fraction.is_empty() || all_digits(fraction))
        }
        None => all_digits(mantissa),
    };
    if !digits_ok {
        return None;
    }
    Some(if has_dot || exponent {
        Numeric::Float
    } else {
        Numeric::Integer
    })
}

/// Reserved float spellings; `-nan.0` remains an ordinary symbol.
fn special_float(text: &str) -> Option<f64> {
    match text {
        "+nan.0" => Some(f64::NAN),
        "+inf.0" => Some(f64::INFINITY),
        "-inf.0" => Some(f64::NEG_INFINITY),
        _ => {
            let bits = text.strip_prefix("+nan.0x")?;
            if bits.len() != 16 || !bits.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                return None;
            }
            let value = f64::from_bits(u64::from_str_radix(bits, 16).ok()?);
            value.is_nan().then_some(value)
        }
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    text: &'a str,
    at: usize,
    depth: usize,
}

impl Parser<'_> {
    fn error(&self, reason: &'static str) -> SexpError {
        let before = &self.text[..self.at];
        let line = 1 + before.bytes().filter(|&byte| byte == b'\n').count();
        let column = self.at - before.rfind('\n').map_or(0, |index| index + 1) + 1;
        SexpError {
            offset: self.at,
            line,
            column,
            reason,
        }
    }

    fn eat(&mut self, byte: u8) -> bool {
        let found = self.bytes.get(self.at) == Some(&byte);
        if found {
            self.at += 1;
        }
        found
    }

    fn skip_ignorable(&mut self) {
        loop {
            match self.bytes.get(self.at) {
                Some(b' ' | b'\t' | b'\n' | b'\r') => self.at += 1,
                Some(b';') => {
                    self.at += 1;
                    while let Some(&byte) = self.bytes.get(self.at) {
                        self.at += 1;
                        if byte == b'\n' {
                            break;
                        }
                    }
                }
                _ => break,
            }
        }
    }

    fn nested(
        &mut self,
        parse: fn(&mut Self) -> Result<Sexp, SexpError>,
    ) -> Result<Sexp, SexpError> {
        if self.depth == MAX_DEPTH {
            return Err(self.error("nesting is too deep"));
        }
        self.depth += 1;
        let value = parse(self);
        self.depth -= 1;
        value
    }

    fn value(&mut self) -> Result<Sexp, SexpError> {
        self.skip_ignorable();
        match self.bytes.get(self.at) {
            Some(b'(') => self.nested(Self::list_items),
            Some(b')') => Err(self.error("unexpected `)`")),
            Some(b'"') => self.quoted(b'"').map(Sexp::Str),
            Some(b'|') => self.quoted(b'|').map(Sexp::Symbol),
            Some(b'#') => self.hash_atom(),
            Some(_) => self.atom(),
            None => Err(self.error("expected a value")),
        }
    }

    fn list_items(&mut self) -> Result<Sexp, SexpError> {
        self.at += 1;
        let mut items = Vec::new();
        loop {
            self.skip_ignorable();
            if self.eat(b')') {
                return Ok(Sexp::List(items));
            }
            if self.at == self.bytes.len() {
                return Err(self.error("unterminated list"));
            }
            items.push(self.value()?);
        }
    }

    /// The bare atom ending at the next delimiter; raw control characters are refused so that
    /// printed atoms are always single-line and safe at a line start.
    fn atom_text(&mut self) -> Result<String, SexpError> {
        let start = self.at;
        while let Some(&byte) = self.bytes.get(self.at) {
            if is_delimiter(byte) {
                break;
            }
            if byte < 0x20 || byte == 0x7f {
                return Err(self.error("control character in an atom"));
            }
            self.at += 1;
        }
        Ok(self.text[start..self.at].to_owned())
    }

    fn hash_atom(&mut self) -> Result<Sexp, SexpError> {
        let text = self.atom_text()?;
        match text.as_str() {
            "#true" => Ok(Sexp::Bool(true)),
            "#false" => Ok(Sexp::Bool(false)),
            "#t" => Ok(Sexp::ShortBool(true)),
            "#f" => Ok(Sexp::ShortBool(false)),
            "#nil" => Ok(Sexp::Nil),
            _ => Err(self.error("unknown `#` atom")),
        }
    }

    fn atom(&mut self) -> Result<Sexp, SexpError> {
        let text = self.atom_text()?;
        if let Some(value) = special_float(&text) {
            return Ok(Sexp::Float(value));
        }
        match numeric_shape(&text) {
            Some(Numeric::Integer) => self.integer(&text),
            Some(Numeric::Float) => {
                let value: f64 = text.parse().map_err(|_| self.error("invalid float"))?;
                if value.is_finite() {
                    Ok(Sexp::Float(value))
                } else {
                    Err(self.error("float is out of range"))
                }
            }
            None => Ok(Sexp::Symbol(text)),
        }
    }

    /// An exact integer: a `+`-signed literal is signed and becomes [`Sexp::Int`] even when
    /// the value also fits `u64`, an unsigned non-negative literal that fits `u64` becomes
    /// [`Sexp::Uint`], everything else that fits `i128` becomes [`Sexp::Int`], and wider
    /// literals are refused.
    fn integer(&self, text: &str) -> Result<Sexp, SexpError> {
        if text.starts_with('+') {
            return text
                .parse::<i128>()
                .map(Sexp::Int)
                .map_err(|_| self.error("integer is out of range"));
        }
        if !text.starts_with('-') {
            if let Ok(value) = text.parse::<u64>() {
                return Ok(Sexp::Uint(value));
            }
        }
        text.parse::<i128>()
            .map(Sexp::Int)
            .map_err(|_| self.error("integer is out of range"))
    }

    /// A double-quoted string or a bar-quoted symbol: `quote` is the terminating byte and the
    /// escaped form of itself. Raw control characters are refused; escapes are `\\`, the quote,
    /// `\n`, `\r`, `\t`, and `\xNN`.
    fn quoted(&mut self, quote: u8) -> Result<String, SexpError> {
        self.at += 1;
        let mut out = String::new();
        loop {
            let start = self.at;
            while let Some(&byte) = self.bytes.get(self.at) {
                if byte == quote || byte == b'\\' {
                    break;
                }
                if byte < 0x20 || byte == 0x7f {
                    return Err(self.error("control character in a quoted atom"));
                }
                self.at += 1;
            }
            out.push_str(&self.text[start..self.at]);
            match self.bytes.get(self.at) {
                Some(&byte) if byte == quote => {
                    self.at += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.at += 1;
                    out.push(self.escape(quote)?);
                }
                _ => return Err(self.error("unterminated quoted atom")),
            }
        }
    }

    fn escape(&mut self, quote: u8) -> Result<char, SexpError> {
        let Some(&byte) = self.bytes.get(self.at) else {
            return Err(self.error("unterminated escape"));
        };
        // Valid escape characters are ASCII; a non-ASCII byte starts a multi-byte character
        // that is not a valid escape, and the cursor must advance past the whole character so
        // the error path slices the input at a character boundary instead of panicking.
        self.at += if byte < 0x80 {
            1
        } else {
            self.text[self.at..]
                .chars()
                .next()
                .map_or(1, char::len_utf8)
        };
        match byte {
            b if b == quote => Ok(b as char),
            b'\\' => Ok('\\'),
            b'n' => Ok('\n'),
            b'r' => Ok('\r'),
            b't' => Ok('\t'),
            b'x' => self.hex_escape(),
            _ => Err(self.error("unknown escape")),
        }
    }

    fn hex_escape(&mut self) -> Result<char, SexpError> {
        let digits = self
            .text
            .get(self.at..self.at + 2)
            .ok_or_else(|| self.error("short \\x escape"))?;
        if !digits.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(self.error("invalid \\x escape"));
        }
        self.at += 2;
        let value =
            u32::from_str_radix(digits, 16).map_err(|_| self.error("invalid \\x escape"))?;
        char::from_u32(value).ok_or_else(|| self.error("invalid \\x escape"))
    }
}

/// Two spaces per nesting level in [`Sexp::to_string_pretty`].
const INDENT: usize = 2;

/// A list shorter than this (including its indentation) prints on one line.
const MAX_WIDTH: usize = 72;

/// Escapes for inside a quoted atom: the quote itself, backslash, the letter escapes, and every
/// control character as `\xNN`, so quoted atoms never contain a raw newline. Every other
/// character, including non-ASCII Unicode, is written as-is.
fn push_escaped(out: &mut String, text: &str, quote: char) {
    for character in text.chars() {
        match character {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if c.is_control() => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push(c),
        }
    }
}

/// Whether `text` can be printed as a bare atom token: it must contain no delimiter or control
/// character, must not shape like a number, float, or `#` atom, and must not start with `+++`
/// (the `.fab` frontmatter delimiter). Everything else prints bar-quoted.
pub(crate) fn bare_symbol(text: &str) -> bool {
    if text.is_empty() || text.starts_with("+++") {
        return false;
    }
    let Some(first) = text.chars().next() else {
        return false;
    };
    if first.is_ascii_digit() || first == '#' || first == '|' {
        return false;
    }
    if text.chars().any(|c| {
        c.is_control() || matches!(c, '(' | ')' | '"' | ';' | '|' | ' ' | '\t' | '\n' | '\r')
    }) {
        return false;
    }
    if matches!(first, '+' | '-' | '.')
        && (numeric_shape(text).is_some() || special_float(text).is_some())
    {
        return false;
    }
    true
}

/// An exact spelling of a float: NaNs carry their bits, infinities keep their
/// sign, and finite values use Rust's shortest round-trip form (always containing a `.` or an
/// exponent, so `-0.0` stays distinct from `0.0` and `1` never reads as a float).
fn print_float(value: f64) -> String {
    if value.is_nan() {
        format!("+nan.0x{:016x}", value.to_bits())
    } else if value == f64::INFINITY {
        "+inf.0".to_owned()
    } else if value == f64::NEG_INFINITY {
        "-inf.0".to_owned()
    } else {
        format!("{value:?}")
    }
}

impl Sexp {
    /// One-line canonical form with single spaces between list elements.
    pub fn to_string_compact(&self) -> String {
        let mut out = String::new();
        self.write_compact(&mut out);
        out
    }

    /// Indented canonical form: a list whose compact width fits the line (including its
    /// indentation) stays on one line, otherwise each element gets its own line two spaces
    /// deeper. Stable for golden tests and diffs: inserting an element never reflows the others,
    /// and no line ever starts with `+++`. The result has no trailing newline.
    pub fn to_string_pretty(&self) -> String {
        let mut out = String::new();
        self.write_pretty(&mut out, 0);
        out
    }

    fn write_compact(&self, out: &mut String) {
        match self {
            Sexp::List(items) => {
                out.push('(');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push(' ');
                    }
                    item.write_compact(out);
                }
                out.push(')');
            }
            Sexp::Symbol(name) => {
                if bare_symbol(name) {
                    out.push_str(name);
                } else {
                    out.push('|');
                    push_escaped(out, name, '|');
                    out.push('|');
                }
            }
            Sexp::Str(value) => {
                out.push('"');
                push_escaped(out, value, '"');
                out.push('"');
            }
            Sexp::Int(value) => {
                // The explicit `+` keeps a signed value that would also fit `Uint` from
                // reading back unsigned, so the variant survives the round trip.
                if (0..=u64::MAX as i128).contains(value) {
                    out.push('+');
                }
                out.push_str(&value.to_string());
            }
            Sexp::Uint(value) => out.push_str(&value.to_string()),
            Sexp::Float(value) => out.push_str(&print_float(*value)),
            Sexp::Bool(true) => out.push_str("#true"),
            Sexp::Bool(false) => out.push_str("#false"),
            Sexp::ShortBool(true) => out.push_str("#t"),
            Sexp::ShortBool(false) => out.push_str("#f"),
            Sexp::Nil => out.push_str("#nil"),
        }
    }

    fn write_pretty(&self, out: &mut String, depth: usize) {
        let Sexp::List(items) = self else {
            self.write_compact(out);
            return;
        };
        let indent = depth * INDENT;
        if items.is_empty()
            || indent < MAX_WIDTH && self.compact_width_bounded(MAX_WIDTH - indent).is_some()
        {
            self.write_compact(out);
            return;
        }
        out.push('(');
        for item in items {
            out.push('\n');
            push_spaces(out, (depth + 1) * INDENT);
            item.write_pretty(out, depth + 1);
        }
        out.push('\n');
        push_spaces(out, indent);
        out.push(')');
    }

    /// Return the exact compact character width if it fits within `limit`, or `None` as soon as
    /// the running width exceeds `limit`. Avoids allocating and formatting whole subtrees just to
    /// discover they exceed `MAX_WIDTH`.
    fn compact_width_bounded(&self, limit: usize) -> Option<usize> {
        let mut used = 0usize;
        self.add_compact_width(&mut used, limit)?;
        Some(used)
    }

    fn add_compact_width(&self, used: &mut usize, limit: usize) -> Option<()> {
        let add = |used: &mut usize, n: usize| -> Option<()> {
            *used = used.checked_add(n)?;
            (*used <= limit).then_some(())
        };
        match self {
            Sexp::List(items) => {
                add(used, 1)?;
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        add(used, 1)?;
                    }
                    item.add_compact_width(used, limit)?;
                }
                add(used, 1)
            }
            Sexp::Symbol(name) => {
                if bare_symbol(name) {
                    add_chars_bounded(used, limit, name)
                } else {
                    add(used, 1)?;
                    add_escaped_width_bounded(used, limit, name, '|')?;
                    add(used, 1)
                }
            }
            Sexp::Str(value) => {
                add(used, 1)?;
                add_escaped_width_bounded(used, limit, value, '"')?;
                add(used, 1)
            }
            Sexp::Int(value) => {
                if (0..=u64::MAX as i128).contains(value) {
                    add(used, 1)?;
                }
                add(used, value.to_string().len())
            }
            Sexp::Uint(value) => add(used, value.to_string().len()),
            Sexp::Float(value) => add(used, print_float(*value).len()),
            Sexp::Bool(true) => add(used, 5),
            Sexp::Bool(false) => add(used, 6),
            Sexp::ShortBool(_) => add(used, 2),
            Sexp::Nil => add(used, 4),
        }
    }
}

fn add_chars_bounded(used: &mut usize, limit: usize, text: &str) -> Option<()> {
    for _ in text.chars() {
        *used += 1;
        if *used > limit {
            return None;
        }
    }
    Some(())
}

fn add_escaped_width_bounded(
    used: &mut usize,
    limit: usize,
    text: &str,
    quote: char,
) -> Option<()> {
    for character in text.chars() {
        let step = match character {
            '\\' | '\n' | '\r' | '\t' => 2,
            c if c == quote => 2,
            c if c.is_control() => 4,
            _ => 1,
        };
        *used += step;
        if *used > limit {
            return None;
        }
    }
    Some(())
}

fn push_spaces(out: &mut String, count: usize) {
    for _ in 0..count {
        out.push(' ');
    }
}

#[cfg(test)]
#[path = "sexp_test.rs"]
mod tests;
